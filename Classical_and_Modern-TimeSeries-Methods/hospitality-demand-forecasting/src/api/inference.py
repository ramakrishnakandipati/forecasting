"""Inference service shared by the Flask API and the Streamlit local fallback."""
import json

import numpy as np
import pandas as pd

from src.api import schemas
from src.api.flow import FlowTracer
from src.config import DATA_DIR, METRICS_DIR, MODELS_DIR, VERSION
from src.data.synthetic_pms import Panel
from src.evaluation.backtest import constrain_to_capacity
from src.features.pace_features import Frame, comp_dates
from src.models.reconciliation import bottom_up, mint_reconcile, summing_matrix
from src.models.suite import ModelSuite
from src.utils.gpu_utils import gpu_info
from src.utils.native_thread import NATIVE

MAX_FUTURE_DAYS = 90
DAY = np.timedelta64(1, "D")
API_MODELS = ["ensemble", "tft", "nhits", "xgboost", "mult_pickup"]


class ForecastError(ValueError):
    """A request that is well formed but cannot be served."""


class InferenceService:
    def __init__(self):
        missing = [p for p in (DATA_DIR / "panel.npz", MODELS_DIR / "suite_meta.json") if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts {missing}. Run: python scripts/run_pipeline.py")
        NATIVE.run(self._load)  # all native model code stays on one thread

    def _load(self):
        self.panel = Panel.load(DATA_DIR / "panel.npz")
        self.suite = ModelSuite.load(MODELS_DIR)
        self.star = self.suite.em.unconstrain(self.panel)
        self.n = len(self.panel.dates)
        self.summary = json.loads((METRICS_DIR / "run_summary.json").read_text(encoding="utf-8"))
        self.tracer = FlowTracer(self)

    # ------------------------------------------------------------------ helpers
    def _date_index(self, day) -> int:
        idx = int((np.datetime64(day, "D") - self.panel.dates[0]).astype(int))
        lo, hi = self._min_index(), self.n - 1 + MAX_FUTURE_DAYS
        if not lo <= idx <= hi:
            raise ForecastError(f"stay_date must be between {self.panel.dates[0] + lo * DAY} and "
                                f"{self.panel.dates[0] + hi * DAY}")
        return idx

    @staticmethod
    def _min_index() -> int:
        return 140

    def _view(self, max_index: int):
        """Writable copy of the panel, extended with calendar-based rows up to `max_index`."""
        p = self.panel
        extra = max(max_index - (self.n - 1), 0)
        view = p.copy()
        star = self.star.copy()
        if not extra:
            return view, star
        pad = lambda a, axis: np.concatenate(  # noqa: E731
            [a, np.zeros(a.shape[:axis] + (extra,) + a.shape[axis + 1:], a.dtype)], axis=axis)
        view.dates = p.dates[0] + np.arange(self.n + extra) * DAY
        view.otb, view.revenue, view.otb_true = pad(view.otb, 1), pad(view.revenue, 1), pad(view.otb_true, 1)
        view.bar, view.event = pad(view.bar, 1), pad(view.event, 1)
        view.censored, star = pad(view.censored, 1), pad(star, 1)
        view.full_lead = np.concatenate([view.full_lead, -np.ones((len(p.properties), extra), np.int16)], 1)
        for d in range(self.n, self.n + extra):
            comps = comp_dates(np.array([d]), np.array([0]), self.n)[0]
            view.otb[:, d] = p.otb[:, comps].mean(axis=1).round()
            view.revenue[:, d] = p.revenue[:, comps].mean(axis=1)
            view.bar[:, d] = p.bar[:, comps].mean(axis=1)
            star[:, d] = view.otb[:, d]
        return view, star

    def _lookup(self, value: str, options: list, label: str) -> int:
        if value not in options:
            raise ForecastError(f"Unknown {label} '{value}'. Valid: {options}")
        return options.index(value)

    def _status(self, d: int) -> str:
        if d >= self.n:
            return "future"
        return "calibration" if str(self.panel.dates[d]) >= self.summary["data"]["production_holdout_start"] \
            else "training"

    def _property_forecast(self, frame, p: int, d: int, t: int, model: str):
        """Trajectories for every segment of a property, plus capacity-constrained finals."""
        n_segs = len(self.panel.segments)
        s = np.arange(p * n_segs, (p + 1) * n_segs)
        traj = self.suite.predict(model, frame, s, np.full(n_segs, d), np.full(n_segs, t))
        final = traj[:, 0, 1].astype(float)[:, None]
        now = frame.panel.otb[s, d, t].astype(float)[:, None]
        sellable = constrain_to_capacity(final, now, frame.panel.capacity[p:p + 1], n_segs)[:, 0]
        return s, traj, sellable

    # ----------------------------------------------------------------- endpoints
    def health(self) -> dict:
        artifacts = sorted(f.name for f in MODELS_DIR.iterdir() if f.is_file())
        device = NATIVE.run(gpu_info)
        return schemas.HealthResponse(status="ok", version=VERSION, device=device,
                                      loaded_artifacts=artifacts).model_dump(mode="json")

    def metadata(self) -> dict:
        p = self.panel
        props = [{"property_id": name, "capacity": int(c)} for name, c in zip(p.properties, p.capacity)]
        return schemas.MetadataResponse(
            properties=props, market_segments=p.segments, models=API_MODELS,
            eval_leads=self.suite.eval_leads, min_stay_date=str(p.dates[0] + self._min_index() * DAY),
            max_stay_date=str(p.dates[-1] + MAX_FUTURE_DAYS * DAY), last_history_date=str(p.dates[-1]),
            scenarios=self._scenarios(), flow_examples=self.tracer.examples(),
            flow_min_date=self.tracer.first_date, flow_max_date=self.tracer.last_date).model_dump(mode="json")

    def _scenarios(self) -> list[dict]:
        p = self.panel
        window = np.arange(self.n - 56, self.n)
        n_segs = len(p.segments)
        dow = (p.dates.astype("int64") + 3) % 7

        def busiest(prop: str, mask) -> str:
            i = p.properties.index(prop)
            candidates = window[mask[window]] if mask[window].any() else window
            rooms = p.otb_true[i * n_segs:(i + 1) * n_segs, :, 0].sum(axis=0)
            return str(p.dates[candidates[rooms[candidates].argmax()]])

        urban, resort, airport = "PROP_URBAN_CONV", "PROP_RESORT_BEACH", "PROP_AIRPORT"
        rows = [
            ("Citywide conference compression", urban, "Transient_BAR",
             busiest(urban, p.event[p.properties.index(urban)] > 0), 30),
            ("Resort peak weekend, OTA demand", resort, "OTA_Discount", busiest(resort, dow == 5), 60),
            ("Airport midweek corporate, late pickup", airport, "Corporate_Neg", busiest(airport, dow == 1), 14),
            ("Urban group block, long lead", urban, "Group", busiest(urban, dow == 2), 60),
            ("Future date (calendar-based curve)", urban, "Transient_BAR", str(p.dates[-1] + 21 * DAY), 21),
        ]
        return [{"name": n, "property_id": a, "market_segment": b, "stay_date": c, "current_lead_time": t}
                for n, a, b, c, t in rows]

    def benchmarks(self) -> dict:
        def table(name):
            frame = pd.read_csv(METRICS_DIR / name)
            return json.loads(frame.to_json(orient="records"))

        return {"metrics": table("benchmarks.csv"), "revenue": table("revenue_metrics.csv"),
                "reconciliation": table("reconciliation_metrics.csv"), "run_summary": self.summary}

    def trajectory(self, req: schemas.TrajectoryRequest) -> dict:
        return NATIVE.run(self._trajectory, req)

    def _trajectory(self, req) -> dict:
        panel = self.panel
        p = self._lookup(req.property_id, panel.properties, "property_id")
        self._lookup(req.market_segment, panel.segments, "market_segment")
        s = panel.series_index(req.property_id, req.market_segment)
        d, t = self._date_index(req.stay_date), req.current_lead_time
        view, star = self._view(d)
        capacity = float(view.capacity[p])

        # Caller overrides rescale the booking curve at and before the cutoff so pace stays consistent.
        def override(array, row, value):
            if value is None:
                return
            current = array[row, d, t]
            if current > 0:
                array[row, d, t:] *= value / current
            else:
                array[row, d, t] = value

        if req.current_otb_rooms is not None and req.current_otb_rooms > capacity:
            raise ForecastError(f"current_otb_rooms exceeds capacity {int(capacity)}")
        override(view.otb, s, req.current_otb_rooms)
        override(view.revenue, s, req.current_otb_revenue)
        override(view.bar, p, req.published_bar)
        if req.event_flag is not None:
            view.event[p, d] = req.event_flag
        frame = Frame(view, star, self.n)
        seg_offset = s - p * len(panel.segments)
        _, traj, sellable = self._property_forecast(frame, p, d, t, req.model_name)
        main = traj[seg_offset]
        rows, one_d, one_t = np.array([s]), np.array([d]), np.array([t])
        mult = self.suite.predict("mult_pickup", frame, rows, one_d, one_t)[0, :, 1]
        fourier = self.suite.predict("fourier", frame, rows, one_d, one_t)[0, :, 1]

        otb_now = float(view.otb[s, d, t])
        revenue_now = float(view.revenue[s, d, t])
        final = float(sellable[seg_offset])
        adr = float(self.suite.adr.predict(frame, rows, one_d, one_t)[0])
        historical = d < self.n
        points = [schemas.TrajectoryPoint(
            lead_time=k, p10=float(main[k, 0]), p50=float(main[k, 1]), p90=float(main[k, 2]),
            mult_pickup=float(mult[k]), fourier=float(fourier[k]),
            actual=float(panel.otb[s, d, k]) if historical else None) for k in range(t, -1, -1)]
        response = schemas.TrajectoryResponse(
            property_id=req.property_id, market_segment=req.market_segment, stay_date=req.stay_date,
            current_lead_time=t, model_name=req.model_name, data_status=self._status(d), capacity=int(capacity),
            current_otb_rooms=otb_now, current_otb_revenue=revenue_now, published_bar=float(view.bar[p, d, t]),
            event_flag=int(view.event[p, d] > 0),
            history=[schemas.HistoryPoint(lead_time=k, otb_rooms=float(view.otb[s, d, k]))
                     for k in range(view.otb.shape[2] - 1, t - 1, -1)],
            trajectory=points, unconstrained_demand_p50=float(main[0, 1]), final_rooms=final,
            pickup_rooms=final - otb_now, marginal_adr=adr,
            total_revenue=revenue_now + (final - otb_now) * adr,
            property_occupancy_pct=100 * min(float(sellable.sum()) / capacity, 1.0),
            mult_pickup_final=float(mult[0]), fourier_final=float(fourier[0]),
            actual_final=float(panel.otb[s, d, 0]) if historical else None,
            sold_out_lead=int(panel.full_lead[p, d]) if historical and panel.full_lead[p, d] >= 0 else None)
        if req.include_bar_sweep:
            response.bar_sweep = self._bar_sweep(frame, p, s, d, t, req.model_name, seg_offset)
            response.compression_history = self._compression_history(p, s)
        return response.model_dump(mode="json")

    def _bar_sweep(self, frame, p, s, d, t, model, seg_offset):
        """Model sensitivity to published BAR (not a causal price-response estimate)."""
        base_bar = frame.panel.bar[p, d].copy()
        otb_now = float(frame.panel.otb[s, d, t])
        revenue_now = float(frame.panel.revenue[s, d, t])
        capacity = float(frame.panel.capacity[p])
        out = []
        for multiplier in np.linspace(0.7, 1.3, 13):
            frame.panel.bar[p, d] = base_bar * multiplier
            _, _, sellable = self._property_forecast(frame, p, d, t, model)
            adr = float(self.suite.adr.predict(frame, np.array([s]), np.array([d]), np.array([t]))[0])
            final = float(sellable[seg_offset])
            out.append(schemas.SweepPoint(
                published_bar=float(base_bar[t] * multiplier), final_rooms=final,
                occupancy_pct=100 * min(float(sellable.sum()) / capacity, 1.0), marginal_adr=adr,
                total_revenue=revenue_now + (final - otb_now) * adr))
        frame.panel.bar[p, d] = base_bar
        return out

    def _compression_history(self, p: int, s: int):
        """Property occupancy against the selected segment's final ADR."""
        n_segs = len(self.panel.segments)
        rows = slice(p * n_segs, (p + 1) * n_segs)
        rooms = self.panel.otb[rows, :, 0].sum(axis=0)
        seg_rooms, seg_money = self.panel.otb[s, :, 0], self.panel.revenue[s, :, 0]
        return [schemas.CompressionPoint(occupancy_pct=float(100 * r / self.panel.capacity[p]),
                                         adr=float(m / n))
                for r, n, m in zip(rooms[-365:], seg_rooms[-365:], seg_money[-365:]) if n > 0]

    def flow(self, req: schemas.FlowRequest) -> dict:
        return NATIVE.run(self._flow, req)

    def _flow(self, req) -> dict:
        panel = self.panel
        p = self._lookup(req.property_id, panel.properties, "property_id")
        self._lookup(req.market_segment, panel.segments, "market_segment")
        if not self.tracer.first_date <= req.stay_date.isoformat() <= self.tracer.last_date:
            raise ForecastError(f"stay_date must be in the backtest window "
                                f"{self.tracer.first_date} to {self.tracer.last_date}")
        s = panel.series_index(req.property_id, req.market_segment)
        trace = self.tracer.trace(p, s, self._date_index(req.stay_date), req.current_lead_time)
        return schemas.FlowResponse(**trace).model_dump(mode="json")

    def batch(self, req: schemas.BatchRequest) -> dict:
        return NATIVE.run(self._batch, req)

    def _batch(self, req) -> dict:
        panel = self.panel
        p = self._lookup(req.property_id, panel.properties, "property_id")
        segments = req.market_segments or panel.segments
        for seg in segments:
            self._lookup(seg, panel.segments, "market_segment")
        first = self._date_index(req.start_date)
        last = self._date_index(np.datetime64(req.start_date, "D") + (req.n_days - 1) * DAY)
        view, star = self._view(last)
        frame = Frame(view, star, self.n)
        dates = np.arange(first, last + 1)
        n_s, n_h, n_segs, n_p = panel.n_series, len(dates), len(panel.segments), len(panel.properties)
        s, d = np.repeat(np.arange(n_s), n_h), np.tile(dates, n_s)
        t = np.full(len(s), req.current_lead_time)

        # The whole hierarchy is forecast so that reconciliation has every level.
        bottom = self.suite.predict(req.model_name, frame, s, d, t, final_only=True)[:, 0, 1]
        bottom = bottom.reshape(n_s, n_h).astype(float)
        top = self.suite.top_forecast(frame, dates)
        s_mat = summing_matrix(n_p, n_segs)
        summed = bottom_up(bottom, s_mat)
        if req.reconciliation == "mint":
            lead = int(self.suite.lead_index(np.array([req.current_lead_time]))[0])
            reconciled = mint_reconcile(np.vstack([top, bottom]), s_mat, self.suite.mint_w[lead])
        else:
            reconciled = summed
        first_bottom = 1 + n_p
        seg_values = reconciled[first_bottom:]
        otb_now = view.otb[s, d, t].reshape(n_s, n_h).astype(float)
        revenue_now = view.revenue[s, d, t].reshape(n_s, n_h).astype(float)
        sellable = constrain_to_capacity(seg_values, otb_now, view.capacity, n_segs)
        adr = self.suite.adr.predict(frame, s, d, t).reshape(n_s, n_h)
        revenue = revenue_now + (sellable - otb_now) * adr

        rows = []
        for seg in segments:
            i = panel.series_index(req.property_id, seg)
            rows += [schemas.BatchRow(
                stay_date=str(view.dates[day]), market_segment=seg, otb_rooms=otb_now[i, h],
                base_rooms=bottom[i, h], reconciled_rooms=seg_values[i, h], sellable_rooms=sellable[i, h],
                marginal_adr=float(adr[i, h]), total_revenue=revenue[i, h]) for h, day in enumerate(dates)]
        aggregates = []
        for level, row in (("property", 1 + p), ("portfolio", 0)):
            aggregates += [schemas.AggregateRow(
                stay_date=str(view.dates[day]), level=level, base_rooms=top[row, h],
                bottom_up_rooms=summed[row, h], reconciled_rooms=reconciled[row, h])
                for h, day in enumerate(dates)]
        return schemas.BatchResponse(
            property_id=req.property_id, capacity=int(view.capacity[p]), model_name=req.model_name,
            reconciliation=req.reconciliation, current_lead_time=req.current_lead_time, rows=rows,
            aggregates=aggregates).model_dump(mode="json")
