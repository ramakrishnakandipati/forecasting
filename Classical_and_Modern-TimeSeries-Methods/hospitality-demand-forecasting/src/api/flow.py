"""Stage-by-stage trace of one forecast, with the metrics that apply at each stage.

Per-example errors come from the rolling-origin backtest (out of sample). Values
labelled "production" come from the models the API serves, which were trained on
almost all history.
"""
import numpy as np
import pandas as pd

from src.config import METRICS_DIR
from src.features.pace_features import FEATURE_NAMES, Frame, build_features, comp_dates
from src.models.gradient_boost_model import MarginalADRModel
from src.models.reconciliation import bottom_up, mint_reconcile, summing_matrix
from src.models.suite import ALL_MODELS

BACKTEST_KEYS = ["property_id", "market_segment", "stay_date", "lead_time"]


class FlowTracer:
    def __init__(self, service):
        self.service = service
        self.panel, self.suite, self.star = service.panel, service.suite, service.star
        self.backtest = pd.read_csv(METRICS_DIR / "backtest_forecasts.csv").set_index(BACKTEST_KEYS).sort_index()
        self.metrics = pd.read_csv(METRICS_DIR / "benchmarks.csv")
        self.revenue = pd.read_csv(METRICS_DIR / "revenue_metrics.csv")
        self.recon = pd.read_csv(METRICS_DIR / "reconciliation_metrics.csv")
        self.em_table = pd.read_csv(METRICS_DIR / "unconstraining.csv")
        dates = self.backtest.index.get_level_values("stay_date")
        self.first_date, self.last_date = dates.min(), dates.max()

    # ----------------------------------------------------------------- examples
    def examples(self) -> list[dict]:
        """One sold-out (censored) and one unconstrained stay date inside the backtest window."""
        panel = self.panel
        window = np.nonzero(panel.dates >= np.datetime64(self.first_date))[0]
        out = []
        for name, prop, segment, censored, lead in (
                ("Example A · sold-out compression date", "PROP_URBAN_CONV", "Transient_BAR", True, 30),
                ("Example B · normal date, late corporate pickup", "PROP_AIRPORT", "Corporate_Neg", False, 14)):
            s = panel.series_index(prop, segment)
            pool = window[panel.censored[s, window] == censored]
            pool = pool if pool.size else window
            demand = panel.otb_true[s, pool, 0]
            rank = demand.argmax() if censored else np.argsort(demand)[len(demand) // 2]
            out.append({"name": name, "property_id": prop, "market_segment": segment,
                        "stay_date": str(panel.dates[pool[rank]]), "current_lead_time": lead})
        return out

    def _lead_rows(self, frame: pd.DataFrame, lead: int) -> pd.DataFrame:
        return frame[frame["lead_time"] == lead]

    # -------------------------------------------------------------------- trace
    def trace(self, p: int, s: int, d: int, t: int) -> dict:
        panel = self.panel
        n_segs = len(panel.segments)
        rows = slice(p * n_segs, (p + 1) * n_segs)
        capacity = float(panel.capacity[p])
        frame = Frame(panel, self.star, len(panel.dates))
        prop, segment, day = panel.properties[p], panel.segments[s % n_segs], str(panel.dates[d])
        one_s, one_d, one_t = np.array([s]), np.array([d]), np.array([t])

        data = {
            "capacity": int(capacity),
            "observed_final": float(panel.otb[s, d, 0]),
            "property_final": float(panel.otb[rows, d, 0].sum()),
            "occupancy_pct": float(100 * panel.otb[rows, d, 0].sum() / capacity),
            "censored": bool(panel.censored[s, d]),
            "sold_out_lead": int(panel.full_lead[p, d]) if panel.full_lead[p, d] >= 0 else None,
            "event_flag": int(panel.event[p, d] > 0),
            "curve": [{"lead_time": k, "observed": float(panel.otb[s, d, k]), "unconstrained": float(self.star[s, d, k]),
                       "true_demand": float(panel.otb_true[s, d, k])} for k in range(panel.otb.shape[2] - 1, -1, -1)],
        }

        truth = float(panel.otb_true[s, d, 0])
        observed, estimate = data["observed_final"], float(self.star[s, d, 0])
        dow = int((panel.dates[d].astype("int64") + 3) % 7)
        unconstraining = {
            "observed": observed, "em_estimate": estimate, "true_demand": truth,
            "mu": float(self.suite.em.mu[s, dow]), "sigma": float(self.suite.em.sigma[s, dow]),
            "error_before": abs(observed - truth), "error_after": abs(estimate - truth),
        }

        row = build_features(frame, one_s, one_d, one_t, np.array([0]))[0]
        comps = comp_dates(one_d, one_t, len(panel.dates))[0]
        features = {
            "values": {name: (None if np.isnan(v) else float(v)) for name, v in zip(FEATURE_NAMES, row)},
            "comparables": [{"stay_date": str(panel.dates[c]), "rooms_at_cutoff": float(self.star[s, c, t]),
                             "final_rooms": float(self.star[s, c, 0])} for c in comps],
        }

        key = (prop, segment, day, t)
        forecasts = []
        if key in self.backtest.index:
            found = self.backtest.loc[[key]].set_index("model")
            forecasts = [{"model": m, "p10": float(found.p10[m]), "p50": float(found.p50[m]),
                          "p90": float(found.p90[m]), "actual_demand": truth,
                          "abs_error": float(abs(found.p50[m] - truth)),
                          "error_pct": float((found.p50[m] - truth) / max(truth, 1.0) * 100),
                          "inside_interval": bool(found.p10[m] - 1e-6 <= truth <= found.p90[m] + 1e-6)}
                         for m in ALL_MODELS if m in found.index]
        trajectory = self.suite.predict("ensemble", frame, one_s, one_d, one_t)[0]
        production = [{"lead_time": k, "p10": float(trajectory[k, 0]), "p50": float(trajectory[k, 1]),
                       "p90": float(trajectory[k, 2])} for k in range(t, -1, -1)]

        otb_now, rev_now = float(panel.otb[s, d, t]), float(panel.revenue[s, d, t])
        adr_hat = float(self.suite.adr.predict(frame, one_s, one_d, one_t)[0])
        ratio, picked, valid = MarginalADRModel.targets(panel, one_s, one_d, one_t)
        seg_s = np.arange(rows.start, rows.stop)
        seg_d, seg_t = np.full(n_segs, d), np.full(n_segs, t)
        property_demand = self.suite.predict("ensemble", frame, seg_s, seg_d, seg_t)[:, 0, 1].astype(float)
        on_books = panel.otb[rows, d, t].astype(float)
        demand = float(property_demand[s - rows.start])
        pickup = demand - otb_now
        total_pickup = property_demand.sum() - on_books.sum()
        if property_demand.sum() > capacity and pickup > 0:
            pickup *= max(capacity - on_books.sum(), 0) / max(total_pickup, 1e-9)
        forecast_revenue = rev_now + pickup * adr_hat
        actual_revenue = float(panel.revenue[s, d, 0])
        revenue = {
            "otb_rooms": otb_now, "otb_revenue": rev_now, "sellable_pickup": float(pickup),
            "marginal_adr": adr_hat,
            "actual_marginal_adr": float(ratio[0] * panel.bar[p, d, t]) if valid[0] else None,
            "forecast_revenue": float(forecast_revenue), "actual_revenue": actual_revenue,
            "error_pct": float((forecast_revenue - actual_revenue) / max(actual_revenue, 1.0) * 100),
        }

        return {
            "property_id": prop, "market_segment": segment, "stay_date": day, "lead_time": t,
            "data": data, "unconstraining": unconstraining, "features": features, "forecasts": forecasts,
            "production_trajectory": production, "revenue": revenue,
            "reconciliation": self._reconcile(frame, p, d, t),
            "stage_metrics": self._stage_metrics(prop, segment, t),
        }

    def _reconcile(self, frame, p: int, d: int, t: int) -> list[dict]:
        panel = self.panel
        n_s, n_p = panel.n_series, len(panel.properties)
        s_mat = summing_matrix(n_p, len(panel.segments))
        bottom = self.suite.predict("ensemble", frame, np.arange(n_s), np.full(n_s, d), np.full(n_s, t),
                                    final_only=True)[:, 0, 1].astype(float)[:, None]
        top = self.suite.top_forecast(frame, np.array([d]))
        lead = int(self.suite.lead_index(np.array([t]))[0])
        base = np.vstack([top, bottom])
        summed = bottom_up(bottom, s_mat)
        mint = mint_reconcile(base, s_mat, self.suite.mint_w[lead])
        truth = s_mat @ panel.otb_true[:, d, 0].astype(float)[:, None]
        return [{"level": level, "base": float(base[i, 0]), "bottom_up": float(summed[i, 0]),
                 "mint": float(mint[i, 0]), "true_demand": float(truth[i, 0])}
                for level, i in (("portfolio", 0), ("property", 1 + p))]

    def _stage_metrics(self, prop: str, segment: str, t: int) -> dict:
        """Aggregate backtest metrics behind each stage, at the evaluated lead nearest to t."""
        lead = int(self.suite.eval_leads[int(self.suite.lead_index(np.array([t]))[0])])
        series = self.em_table[(self.em_table.property_id == prop) & (self.em_table.market_segment == segment)]

        def error(column):
            if not len(series):
                return None
            return float((series[column] - series.true_demand).abs().sum() / series.true_demand.sum())

        scoped = self.metrics[(self.metrics.target == "unconstrained_truth") & (self.metrics.scope == "segment")]
        scoped = scoped[(scoped.market_segment == segment) & (scoped.lead_time == lead)]
        gain = self.suite.xgb.booster.get_score(importance_type="gain")
        total = sum(gain.values()) or 1.0
        top = sorted(gain.items(), key=lambda kv: -kv[1])[:8]
        recon = self._lead_rows(self.recon, lead)
        return {
            "eval_lead": lead,
            "series_censored_dates": int(len(series)),
            "series_wmape_censored": error("observed_censored"),
            "series_wmape_em": error("em_unconstrained"),
            "feature_importance": [{"feature": k, "share": v / total} for k, v in top],
            "models": [{"model": r.model, "wmape": r.wmape, "bias": r.bias_mpe, "skill": r.skill_score,
                        "pinball": r.pinball, "coverage": r.coverage_80} for r in scoped.itertuples()],
            "revenue": self._lead_rows(self.revenue, lead)[["model", "revenue_wmape", "revenue_bias"]]
            .to_dict(orient="records"),
            "reconciliation": recon[["method", "level", "wmape"]].to_dict(orient="records"),
        }
