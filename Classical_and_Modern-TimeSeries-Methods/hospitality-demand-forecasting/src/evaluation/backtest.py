"""Rolling-origin cross-validation and forecast metrics.

A fold trains only on stay dates that had completed before its earliest forecast
date (test start - max lead). Forecast Bias is the aggregate percentage error
sum(pred - actual) / sum(actual), which stays stable when single actuals are small.
"""
import numpy as np
import pandas as pd

from src.models.reconciliation import bottom_up, mint_reconcile, summing_matrix
from src.models.suite import ALL_MODELS, ModelSuite
from src.utils.logger import get_logger, log_event

log = get_logger("backtest")
TARGETS = {"unconstrained_truth": "y_true", "observed": "y_obs"}


def wmape(actual, pred) -> float:
    return float(np.abs(pred - actual).sum() / max(np.abs(actual).sum(), 1e-9))


def bias(actual, pred) -> float:
    return float((pred - actual).sum() / max(np.abs(actual).sum(), 1e-9))


def pinball_loss(actual, pred, quantile: float) -> float:
    err = actual - pred
    return float(np.maximum(quantile * err, (quantile - 1) * err).mean())


def make_folds(n_days: int, cfg: dict) -> list[dict]:
    bt, max_lead = cfg["backtest"], cfg["data"]["max_lead"]
    folds = []
    for i in range(bt["n_folds"]):
        test_start = n_days - (bt["n_folds"] - i) * bt["test_days"]
        train_end = test_start - max_lead
        folds.append({
            "fold": i + 1,
            "fit": np.arange(bt["min_history_days"], train_end - bt["val_days"]),
            "val": np.arange(train_end - bt["val_days"], train_end),
            "test": np.arange(test_start, test_start + bt["test_days"]),
        })
    return folds


def constrain_to_capacity(pred, otb_now, capacity, n_segs):
    """Scale segment pickups down where a property's total forecast exceeds capacity. [S, H]."""
    out = pred.copy()
    for p, cap in enumerate(capacity):
        rows = slice(p * n_segs, (p + 1) * n_segs)
        total, on_books = pred[rows].sum(0), otb_now[rows].sum(0)
        pickup = total - on_books
        scale = np.where((total > cap) & (pickup > 0), np.maximum(cap - on_books, 0) / np.maximum(pickup, 1e-9), 1.0)
        out[rows] = otb_now[rows] + (pred[rows] - otb_now[rows]) * scale
    return out


def evaluate_fold(suite, panel, fold: dict):
    frame = suite.frame(panel)
    test = fold["test"]
    n_s, n_h, n_segs = panel.n_series, len(test), len(panel.segments)
    s = np.repeat(np.arange(n_s), n_h)
    d = np.tile(test, n_s)
    dates = panel.dates[d].astype(str)
    s_mat = summing_matrix(len(panel.properties), n_segs)
    top_base = suite.top_forecast(frame, test)
    true_final = panel.otb_true[:, test, 0]
    records, revenue_rows, recon_rows = [], [], []
    for j, lead in enumerate(suite.eval_leads):
        t = np.full(len(s), lead)
        otb_now = panel.otb[s, d, t]
        adr_hat = suite.adr.predict(frame, s, d, t).reshape(n_s, n_h)
        rev_now = panel.revenue[s, d, t].reshape(n_s, n_h)
        rev_actual = panel.revenue[s, d, 0]
        for model in ALL_MODELS:
            q = suite.predict(model, frame, s, d, t, final_only=True)[:, 0, :]
            records.append(pd.DataFrame({
                "fold": fold["fold"], "model": model, "lead_time": lead,
                "property_id": np.array(panel.properties)[panel.prop_of(s)],
                "market_segment": np.array(panel.segments)[panel.seg_of(s)],
                "stay_date": dates, "otb_rooms": otb_now,
                "p10": q[:, 0], "p50": q[:, 1], "p90": q[:, 2],
                "y_obs": panel.otb[s, d, 0], "y_true": panel.otb_true[s, d, 0],
                "censored": panel.censored[s, d]}))
            pred = q[:, 1].reshape(n_s, n_h).astype(float)
            now = otb_now.reshape(n_s, n_h).astype(float)
            sellable = constrain_to_capacity(pred, now, panel.capacity, n_segs)
            revenue = rev_now + (sellable - now) * adr_hat
            revenue_rows.append({"fold": fold["fold"], "model": model, "lead_time": lead,
                                 "abs_err": float(np.abs(revenue.ravel() - rev_actual).sum()),
                                 "err": float((revenue.ravel() - rev_actual).sum()),
                                 "actual": float(rev_actual.sum())})
            if model == "ensemble":
                base = np.vstack([top_base, pred])
                variants = {"base": base, "bottom_up": bottom_up(pred, s_mat),
                            "mint": mint_reconcile(base, s_mat, suite.mint_w[j])}
                truth = s_mat @ true_final
                levels = {"portfolio": slice(0, 1), "property": slice(1, 1 + len(panel.properties)),
                          "segment": slice(1 + len(panel.properties), None)}
                for method, values in variants.items():
                    for level, rows in levels.items():
                        recon_rows.append({"fold": fold["fold"], "lead_time": lead, "method": method,
                                           "level": level,
                                           "abs_err": float(np.abs(values[rows] - truth[rows]).sum()),
                                           "actual": float(truth[rows].sum())})
    return pd.concat(records, ignore_index=True), pd.DataFrame(revenue_rows), pd.DataFrame(recon_rows)


def summarize(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Long metrics table across lead times, segments and properties for both targets."""
    rows = []
    scopes = [("lead", []), ("segment", ["market_segment"]), ("property", ["property_id"]), ("overall", None)]
    for target, column in TARGETS.items():
        for scope, extra in scopes:
            keys = ["model"] if extra is None else ["model", "lead_time", *extra]
            for key, g in forecasts.groupby(keys, sort=False):
                key = key if isinstance(key, tuple) else (key,)
                y = g[column].to_numpy(float)
                row = {"target": target, "scope": scope, **dict(zip(keys, key))}
                row.update(
                    wmape=wmape(y, g["p50"].to_numpy(float)), bias_mpe=bias(y, g["p50"].to_numpy(float)),
                    pinball=float(np.mean([pinball_loss(y, g[c].to_numpy(float), q)
                                           for c, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))])),
                    coverage_80=float(((y >= g["p10"] - 1e-6) & (y <= g["p90"] + 1e-6)).mean()),
                    n=len(g))
                rows.append(row)
    table = pd.DataFrame(rows)
    keys = ["target", "scope", "lead_time", "market_segment", "property_id"]
    for col in keys:
        if col not in table:
            table[col] = np.nan
    reference = table[table["model"] == "mult_pickup"][keys + ["wmape"]].rename(columns={"wmape": "ref"})
    table = table.merge(reference, on=keys, how="left")
    table["skill_score"] = 1 - table["wmape"] / table["ref"]
    return table.drop(columns="ref")


def run_backtest(panel, cfg: dict):
    forecasts, revenue, recon = [], [], []
    for fold in make_folds(len(panel.dates), cfg):
        log.info("fold %d: fit %d dates, val %d, test %d", fold["fold"], len(fold["fit"]),
                 len(fold["val"]), len(fold["test"]))
        suite = ModelSuite.train(panel, cfg, fold["fit"], fold["val"], tag=f"fold{fold['fold']}")
        f, rv, rc = evaluate_fold(suite, panel, fold)
        forecasts.append(f)
        revenue.append(rv)
        recon.append(rc)
        for model, g in f.groupby("model", sort=False):
            log_event("evaluation_audit.jsonl", "fold_scored", fold=fold["fold"], model=model,
                      test_start=str(panel.dates[fold["test"][0]]), test_end=str(panel.dates[fold["test"][-1]]),
                      train_end=str(panel.dates[fold["val"][-1]]),
                      wmape_truth=wmape(g["y_true"].to_numpy(float), g["p50"].to_numpy(float)))
    forecasts = pd.concat(forecasts, ignore_index=True)

    rev = pd.concat(revenue).groupby(["model", "lead_time"], sort=False)[["abs_err", "err", "actual"]].sum()
    rev["revenue_wmape"] = rev["abs_err"] / rev["actual"]
    rev["revenue_bias"] = rev["err"] / rev["actual"]
    rec = pd.concat(recon).groupby(["method", "level", "lead_time"], sort=False)[["abs_err", "actual"]].sum()
    rec["wmape"] = rec["abs_err"] / rec["actual"]
    return (forecasts, summarize(forecasts), rev[["revenue_wmape", "revenue_bias"]].reset_index(),
            rec[["wmape"]].reset_index())


def unconstraining_report(panel, em) -> pd.DataFrame:
    """Censored dates with observed, EM-unconstrained and true demand."""
    star = em.unconstrain(panel)
    s, d = np.nonzero(panel.censored)
    return pd.DataFrame({
        "property_id": np.array(panel.properties)[panel.prop_of(s)],
        "market_segment": np.array(panel.segments)[panel.seg_of(s)],
        "stay_date": panel.dates[d].astype(str),
        "observed_censored": panel.otb[s, d, 0], "em_unconstrained": star[s, d, 0],
        "true_demand": panel.otb_true[s, d, 0]})
