"""Training, backtesting, nightly updates, forecasting and artifact serialisation."""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from src.data.generator import SEGMENTS, PaceData, generate_pace_data
from src.models import dlm_kalman as kf
from src.models.bayesian_hmc import (Buckets, Posterior, curve_diagnostics, fit_bayesian,
                                     make_buckets, predict)
from src.models.ensemble_reconcile import (aggregate_property, blend_draws, finalise,
                                           kalman_weight, quantile_summary)
from src.pipeline.flow import build_flow
from src.utils.config import load_settings
from src.utils.hardware import hardware_status
from src.utils.metrics import crps_ensemble, evaluate_samples, mae, wape
from src.utils.worker import COMPUTE

log = logging.getLogger("hbf.pipeline")
_KALMAN_FIELDS = ("m", "C", "baseline", "V", "G", "W", "F", "base_mean", "alpha")
SCENARIOS = {"renovation": "renovation", "citywide_event": "event", "competitor_entry": "competitor"}


class StateError(RuntimeError):
    """The request is valid but the service is not in a state to honour it."""


def _round(values: np.ndarray, digits: int = 2) -> list:
    return np.round(np.asarray(values, float), digits).tolist()


class ForecastingService:
    """Owns the data, the fitted models and the training jobs.

    Public compute methods run on one worker thread, which also serialises access.
    """

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or load_settings()
        self.dir = Path(self.settings["paths"]["artifacts"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data: PaceData | None = None
        self.data_config: dict[str, Any] = {}
        self.kalman: kf.KalmanState | None = None
        self.posterior: Posterior | None = None
        self.model_meta: dict[str, Any] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self._flow_cache: tuple[tuple, dict[str, Any]] | None = None
        self._jobs_lock = threading.Lock()
        self.hardware = COMPUTE.run(hardware_status)
        COMPUTE.run(self._load)

    # ------------------------------------------------------------------ persistence
    @property
    def buckets(self) -> Buckets:
        assert self.data is not None
        return make_buckets(self.settings["bayes"]["lead_edges"], self.data.max_lead)

    def _load(self) -> None:
        data_file, model_file = self.dir / "data.npz", self.dir / "model.npz"
        if not data_file.exists():
            return
        self.data = PaceData.load(data_file)
        self.data_config = json.loads((self.dir / "data.json").read_text())
        if not model_file.exists():
            return
        self.model_meta = json.loads((self.dir / "model.json").read_text())
        with np.load(model_file, allow_pickle=False) as raw:
            self.kalman = kf.KalmanState(**{k: raw[f"kf_{k}"] for k in _KALMAN_FIELDS},
                                         asof_index=int(raw["kf_asof_index"]))
            samples = {k[3:]: raw[k] for k in raw.files if k.startswith("bx_")}
            self.posterior = Posterior(samples, raw["centre"], self.model_meta["diagnostics"])

    def _save_data(self) -> None:
        assert self.data is not None
        self.data.save(self.dir / "data.npz")
        (self.dir / "data.json").write_text(json.dumps(self.data_config))

    def _save_model(self) -> None:
        assert self.kalman is not None and self.posterior is not None
        arrays = {f"kf_{k}": getattr(self.kalman, k) for k in _KALMAN_FIELDS}
        arrays["kf_asof_index"] = np.array(self.kalman.asof_index)
        arrays.update({f"bx_{k}": v for k, v in self.posterior.samples.items()})
        arrays["centre"] = self.posterior.centre
        np.savez_compressed(self.dir / "model.npz", **arrays)
        (self.dir / "model.json").write_text(json.dumps(self.model_meta, indent=2))

    def _require_data(self) -> PaceData:
        if self.data is None:
            raise StateError("no dataset yet: call POST /api/data/generate first")
        return self.data

    def _require_model(self) -> tuple[PaceData, kf.KalmanState, Posterior]:
        data = self._require_data()
        if self.kalman is None or self.posterior is None:
            raise StateError("no trained model: call POST /api/train first")
        return data, self.kalman, self.posterior

    def status(self) -> dict[str, Any]:
        """Cheap, lock-free status for health checks (never blocks on training)."""
        return {
            "data_ready": self.data is not None,
            "model_ready": self.posterior is not None,
            "as_of_date": str(self.data.asof_date) if self.data is not None else None,
            "model": {k: self.model_meta.get(k) for k in ("mode", "trained_at", "train_seconds")}
            if self.posterior is not None else None,
        }

    def _date_index(self, value: str) -> int:
        data = self._require_data()
        try:
            day = np.datetime64(value, "D")
        except ValueError as exc:
            raise ValueError(f"invalid date '{value}', expected YYYY-MM-DD") from exc
        return int((day - data.dates[0]).astype(int))

    # ------------------------------------------------------------------ data
    def generate(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = copy.deepcopy(self.settings["data"])
        for key, value in (overrides or {}).items():
            if key not in cfg:
                raise ValueError(f"unknown data option '{key}'")
            if isinstance(cfg[key], dict):
                if not isinstance(value, dict) or set(value) - set(cfg[key]):
                    raise ValueError(f"'{key}' accepts only {sorted(cfg[key])}")
                cfg[key].update(value)
            else:
                cfg[key] = type(cfg[key])(value)
        if cfg["max_lead"] != self.settings["data"]["max_lead"]:
            raise ValueError("max_lead is fixed by the settings file")
        if not 60 <= cfg["history_days"] < cfg["n_stay_days"] <= 1500:
            raise ValueError("require 60 <= history_days < n_stay_days <= 1500")

        def work() -> dict[str, Any]:
            self.data = generate_pace_data(cfg)
            self.data_config = cfg
            # A model trained on other data must not be served.
            self.kalman, self.posterior, self.model_meta = None, None, {}
            self._flow_cache = None
            for name in ("model.npz", "model.json"):
                (self.dir / name).unlink(missing_ok=True)
            self._save_data()
            observed = self.data.to_frame(observed_only=True)
            observed.to_parquet(self.dir / "booking_snapshots.parquet", index=False)
            self.data.to_frame(observed_only=False).to_parquet(
                self.dir / "ground_truth.parquet", index=False)
            return {"rows": len(observed), "stay_dates": self.data.n_dates,
                    "segments": list(SEGMENTS), "as_of_date": str(self.data.asof_date),
                    "artifacts": str(self.dir)}

        return COMPUTE.run(work)

    def data_summary(self, segment: str | None = None) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            data = self._require_data()
            idx = self._segments(segment)
            mask = data.observed_mask()
            past = np.arange(data.n_dates) <= data.asof_index
            leads = data.max_lead - np.arange(data.n_steps)
            curves = {SEGMENTS[i]: _round(data.otb[past, i][:, ::-1].mean(axis=0)) for i in idx}
            lo = max(data.asof_index - 90, 0)
            hi = min(data.asof_index + 91, data.n_dates)
            pickup = (data.arrivals - data.cancels)[lo:hi][:, idx].sum(axis=1)
            grid = np.where(mask[lo:hi], pickup, np.nan)[:, ::-1]
            rooms = data.otb_at_asof()[:, idx].sum(axis=1)
            sparsity = {SEGMENTS[i]: round(float((data.arrivals[past, i] == 0).mean()), 3) for i in idx}
            return {
                "as_of_date": str(data.asof_date),
                "config": self.data_config,
                "dates": data.dates.astype(str).tolist(),
                "rooms_on_books": _round(rooms),
                "capacity": _round(data.capacity),
                "renovation_flag": _round(data.renovation),
                "competitor_entry_flag": _round(data.competitor),
                "citywide_event_flag": _round(data.event),
                "lead_times": leads[::-1].tolist(),
                "booking_curves": curves,
                "zero_pickup_share": sparsity,
                "heatmap": {"stay_dates": data.dates[lo:hi].astype(str).tolist(),
                            "values": [[None if np.isnan(v) else float(v) for v in row]
                                       for row in grid]},
            }

        return COMPUTE.run(work)

    @staticmethod
    def _segments(segment: str | None) -> list[int]:
        if segment in (None, "", "All"):
            return list(range(len(SEGMENTS)))
        if segment not in SEGMENTS:
            raise ValueError(f"unknown segment '{segment}', expected one of {list(SEGMENTS)}")
        return [SEGMENTS.index(segment)]

    # ------------------------------------------------------------------ forecasting core
    def _draws(self, data: PaceData, kalman: kf.KalmanState, posterior: Posterior, rows: np.ndarray,
               flags: dict[str, np.ndarray] | None = None, blend: bool = True,
               seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blended (arrivals, cancels, ADR) draws as (draws, N, M, bucket)."""
        buckets = make_buckets(self.settings["bayes"]["lead_edges"], data.max_lead)
        asof = kalman.asof_index
        # Predict on a padded row count so the compiled shape is reused across requests.
        size = min(int(np.ceil(len(rows) / 30)) * 30, data.n_dates)
        padded = np.concatenate([rows, np.repeat(rows[-1:], size - len(rows))])
        padded_flags = None
        if flags is not None:
            padded_flags = {k: np.concatenate([v, np.repeat(v[-1:], size - len(rows))])
                            for k, v in flags.items()}
        arr, can, adr = predict(posterior, data, buckets, padded, asof_index=asof,
                                flags=padded_flags, seed=seed)
        if blend:
            n_draws = arr.shape[0]
            k_arr, k_can = kf.sample_future_counts(kalman, data, padded, n_draws, seed=seed + 1)
            cfg = self.settings["blend"]
            weight = kalman_weight(buckets.mid, cfg["lead_cutoff"], cfg["width"])
            arr = blend_draws(k_arr @ buckets.matrix, arr, weight)
            can = blend_draws(k_can @ buckets.matrix, can, weight)
        n = len(rows)
        return arr[:, :n], can[:, :n], adr[:, :n]

    def _outcomes(self, data: PaceData, asof: int, rows: np.ndarray, arr: np.ndarray,
                  can: np.ndarray, adr: np.ndarray) -> dict[str, np.ndarray]:
        return finalise(data.otb_at_asof(asof)[rows], data.adr_on_books(asof)[rows], arr, can, adr)

    # ------------------------------------------------------------------ training
    def _backtest(self, data: PaceData) -> dict[str, Any]:
        """Rolling-origin evaluation of the blended forecast against additive pickup."""
        cfg = self.settings["backtest"]
        horizon = int(cfg["horizon"])
        buckets = self.buckets
        samples, actuals, naive, origins = [], [], [], []
        final = data.otb[:, :, -1]
        for k in range(int(cfg["n_origins"]), 0, -1):
            origin = data.asof_index - k * horizon
            if origin < 60:
                continue
            kalman = kf.fit_kalman(data, self.settings["kalman"], asof_index=origin)
            posterior = fit_bayesian(data, buckets, self.settings["bayes"], "svi",
                                     asof_index=origin, seed=k)
            rows = np.arange(origin + 1, origin + 1 + horizon)
            arr, can, adr = self._draws(data, kalman, posterior, rows)
            samples.append(self._outcomes(data, origin, rows, arr, can, adr)["rooms"])
            actuals.append(final[rows])
            # Additive pickup: today's books plus the average past pickup from the same lead.
            on_books = data.otb_at_asof(origin)
            steps = data.last_step(origin)[rows]
            history = np.arange(origin + 1)
            base = np.zeros((len(rows), len(SEGMENTS)))
            for i, (row, step) in enumerate(zip(rows, steps)):
                same = history[data.dow[history] == data.dow[row]]
                then = data.otb[same, :, step] if step >= 0 else 0.0
                base[i] = on_books[row] + (final[same] - then).mean(axis=0)
            naive.append(np.maximum(base, 0))
            origins.append(str(data.dates[origin]))
        if not samples:
            return {"skipped": "not enough history for a backtest"}
        s = np.concatenate(samples, axis=1)  # (D, N, M)
        y = np.concatenate(actuals, axis=0)
        b = np.concatenate(naive, axis=0)
        seg_level = evaluate_samples(s.reshape(s.shape[0], -1), y.reshape(-1))
        prop_level = evaluate_samples(aggregate_property(s), aggregate_property(y))
        return {
            "origins": origins, "horizon_days": horizon, "inference": "svi",
            "segment_date": seg_level, "property_date": prop_level,
            "baseline_pickup": {
                "segment_date": {"wape": wape(y, b), "mae": mae(y, b)},
                "property_date": {"wape": wape(y.sum(1), b.sum(1)), "mae": mae(y.sum(1), b.sum(1))}},
            "by_segment": {name: {"wape": wape(y[:, i], np.median(s[:, :, i], axis=0)),
                                  "crps": crps_ensemble(s[:, :, i], y[:, i]),
                                  "baseline_wape": wape(y[:, i], b[:, i])}
                           for i, name in enumerate(SEGMENTS)},
        }

    def _train(self, mode: str, run_backtest: bool) -> dict[str, Any]:
        data = self._require_data()
        start = time.perf_counter()
        kalman = kf.fit_kalman(data, self.settings["kalman"])
        kalman_seconds = time.perf_counter() - start
        t0 = time.perf_counter()
        posterior = fit_bayesian(data, self.buckets, self.settings["bayes"], mode)
        bayes_seconds = time.perf_counter() - t0
        metrics = self._backtest(data) if run_backtest else {"skipped": "disabled by request"}
        meta = {
            "mode": mode, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "as_of_date": str(data.asof_date), "backend": self.hardware["backend"],
            "kalman_seconds": round(kalman_seconds, 2), "bayes_seconds": round(bayes_seconds, 2),
            "train_seconds": round(time.perf_counter() - start, 2),
            "diagnostics": posterior.diagnostics, "metrics": metrics,
        }
        self.kalman, self.posterior, self.model_meta = kalman, posterior, meta
        self._save_model()
        return meta

    @staticmethod
    def _check_mode(mode: str) -> str:
        mode = str(mode).lower()
        if mode not in ("svi", "nuts"):
            raise ValueError("mode must be 'svi' or 'nuts'")
        return mode

    def train(self, mode: str = "svi", run_backtest: bool = True) -> dict[str, Any]:
        mode = self._check_mode(mode)
        self._require_data()
        return COMPUTE.run(lambda: self._train(mode, run_backtest))

    def start_training(self, mode: str, run_backtest: bool = True) -> dict[str, Any]:
        """Queue training and return immediately with a job id."""
        mode = self._check_mode(mode)
        self._require_data()
        with self._jobs_lock:
            if any(j["status"] in ("queued", "running") for j in self.jobs.values()):
                raise StateError("a training job is already running")
            job_id = uuid.uuid4().hex[:12]
            job: dict[str, Any] = {"job_id": job_id, "status": "queued", "mode": mode}
            self.jobs[job_id] = job
            response = dict(job)

        def work() -> None:
            job["status"] = "running"
            try:
                job["result"] = self._train(mode, run_backtest)
                job["status"] = "completed"
            except Exception as exc:  # surfaced through the job status endpoint
                log.exception("training job %s failed", job_id)
                job["error"], job["status"] = str(exc), "failed"

        COMPUTE.submit(work)
        return response

    def job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return dict(self.jobs[job_id])

    def diagnostics(self) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            data, _, posterior = self._require_model()
            return {**self.model_meta, "curves": curve_diagnostics(posterior, data, self.buckets)}

        return COMPUTE.run(work)

    def flow(self) -> dict[str, Any]:
        """Two worked out-of-sample examples traced through every stage (cached)."""
        def work() -> dict[str, Any]:
            data, _, _ = self._require_model()
            key = (self.model_meta.get("trained_at"), data.asof_index)
            if self._flow_cache is None or self._flow_cache[0] != key:
                result = build_flow(data, self.settings, self.buckets, self._overbooking)
                result["backtest"] = self.model_meta["metrics"]
                self._flow_cache = (key, result)
            return self._flow_cache[1]

        return COMPUTE.run(work)

    # ------------------------------------------------------------------ nightly update
    def nightly_update(self, snapshot_date: str | None = None, shock_multiplier: float = 1.0,
                       segment: str | None = None,
                       records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Ingest tomorrow's snapshot, either supplied or simulated from ground truth.

        With `records`, any open (stay_date, segment) not listed had no activity.
        """
        if not 0.0 <= shock_multiplier <= 20.0:
            raise ValueError("shock_multiplier must be between 0 and 20")
        shocked = self._segments(segment)

        def work() -> dict[str, Any]:
            data, state, _ = self._require_model()
            new_asof = state.asof_index + 1
            if new_asof >= data.n_dates - 1:
                raise StateError("no further stay dates left to update")
            expected = str(data.dates[new_asof])
            if snapshot_date and snapshot_date != expected:
                raise StateError(f"next snapshot must be {expected}, got {snapshot_date}")

            S, M = data.n_dates, len(SEGMENTS)
            lead = np.arange(S) - new_asof
            is_open = (lead >= 0) & (lead <= data.max_lead)
            rows = np.where(is_open)[0]
            steps = data.max_lead - lead[rows]
            if records is None:
                arrivals, cancels = np.zeros((S, M)), np.zeros((S, M))
                arrivals[rows] = data.arrivals[rows, :, steps]
                cancels[rows] = data.cancels[rows, :, steps]
                arrivals[:, shocked] = np.round(arrivals[:, shocked] * shock_multiplier)
            else:
                arrivals, cancels = np.zeros((S, M)), np.zeros((S, M))
                for rec in records:
                    try:
                        s = self._date_index(rec["stay_date"])
                        m = SEGMENTS.index(rec["segment"])
                        a, c = float(rec["arrivals"]), float(rec.get("cancels", 0))
                    except (KeyError, TypeError) as exc:
                        raise ValueError("each record needs stay_date, segment, arrivals") from exc
                    if not (0 <= s < S and is_open[s]):
                        raise ValueError(f"stay_date {rec['stay_date']} is not open on {expected}")
                    if not (np.isfinite(a) and np.isfinite(c) and a >= 0 and c >= 0):
                        raise ValueError("arrivals and cancels must be non-negative numbers")
                    arrivals[s, m], cancels[s, m] = a, c

            before_mean, before_var = kf.expected_remaining(state, data, rows)
            before_otb = data.otb_at_asof(state.asof_index)[rows]

            # Write the snapshot into the cube, keeping later on-books values consistent.
            prior = np.where(steps[:, None] > 0, data.otb[rows, :, np.maximum(steps - 1, 0)], 0.0)
            cancels[rows] = np.minimum(cancels[rows], prior + arrivals[rows])
            old_net = data.arrivals[rows, :, steps] - data.cancels[rows, :, steps]
            delta = arrivals[rows] - cancels[rows] - old_net
            for i, (row, step) in enumerate(zip(rows, steps)):
                data.arrivals[row, :, step] = arrivals[row]
                data.cancels[row, :, step] = cancels[row]
                data.otb[row, :, step:] = np.maximum(data.otb[row, :, step:] + delta[i][:, None], 0)

            tic = time.perf_counter()
            updated = kf.nightly_update(state, data, new_asof, arrivals, cancels,
                                        np.ones((S, M), bool))
            update_ms = (time.perf_counter() - tic) * 1000
            data.asof_index = new_asof
            self.kalman = updated
            self._save_data()
            self._save_model()

            after_mean, after_var = kf.expected_remaining(updated, data, rows)
            after_otb = data.otb_at_asof(new_asof)[rows]
            before = np.maximum(before_otb + before_mean, 0)
            after = np.maximum(after_otb + after_mean, 0)
            keep = rows > new_asof
            shift = after[keep] - before[keep]
            dates = data.dates[rows[keep]].astype(str)
            movers = np.dstack(np.unravel_index(np.argsort(-np.abs(shift), axis=None)[:15],
                                                shift.shape))[0]
            return {
                "snapshot_date": expected,
                "update_ms": round(update_ms, 2),
                "series_updated": int(len(rows) * M * 2),
                "stay_dates": dates.tolist(),
                "actual_pickup": _round(arrivals[rows[keep]].sum(1) - cancels[rows[keep]].sum(1)),
                "before_mean": _round(before[keep].sum(1)),
                "after_mean": _round(after[keep].sum(1)),
                "before_sd": _round(np.sqrt(before_var[keep].sum(1))),
                "after_sd": _round(np.sqrt(after_var[keep].sum(1))),
                "top_movers": [{
                    "stay_date": str(dates[i]), "segment": SEGMENTS[j],
                    "before": round(float(before[keep][i, j]), 2),
                    "after": round(float(after[keep][i, j]), 2),
                    "shift": round(float(shift[i, j]), 2)} for i, j in movers],
            }

        return COMPUTE.run(work)

    def kalman_trace(self, stay_date: str, segment: str) -> dict[str, Any]:
        """Filtered and smoothed arrival path for one series."""
        def work() -> dict[str, Any]:
            data, state, _ = self._require_model()
            s = self._date_index(stay_date)
            if not 0 <= s < data.n_dates or segment not in SEGMENTS:
                raise ValueError("unknown stay_date or segment")
            m = SEGMENTS.index(segment)
            observed = data.observed_mask(state.asof_index)[s].astype(np.float32)
            base = state.baseline[m, 0, data.dow[s]]
            y = np.log1p(data.arrivals[s, m]) - base
            level = state.base_mean[m, 0, data.dow[s]]
            mean, cov, pred, pred_cov = kf.filter_series(
                jnp.asarray(y, jnp.float32), jnp.asarray(observed), jnp.asarray(state.F),
                jnp.asarray(state.V[m, 0]), jnp.asarray(state.G), jnp.asarray(state.W),
                jnp.asarray(kf.C0))
            smooth, _ = kf.smooth_series(mean, cov, pred, pred_cov, jnp.asarray(state.G))
            F = state.F

            def to_rooms(states: np.ndarray, spread: np.ndarray | float = 0.0) -> list:
                value = np.einsum("ti,ti->t", F, states) + spread
                return _round(level * np.exp(np.clip(value, -4.0, 2.0)), 3)

            f_mean = np.array(mean)
            sd = np.sqrt(np.einsum("ti,tij,tj->t", F, np.array(cov), F))
            seen = observed > 0
            return {
                "stay_date": stay_date, "segment": segment,
                "lead_time": (data.max_lead - np.arange(data.n_steps)).tolist(),
                "observed": [float(v) if o else None for v, o in zip(data.arrivals[s, m], seen)],
                "filtered": to_rooms(f_mean), "smoothed": to_rooms(np.array(smooth)),
                "lower": to_rooms(f_mean, -1.28 * sd), "upper": to_rooms(f_mean, 1.28 * sd),
                "is_observed": seen.tolist(),
            }

        return COMPUTE.run(work)

    # ------------------------------------------------------------------ forecast
    def _overbooking(self, rooms: np.ndarray, gross: np.ndarray, capacity: float,
                     walk: float, spoil: float, rng: np.random.Generator) -> dict[str, Any]:
        """Expected-cost-minimising buffer from posterior show-rate draws."""
        show = np.clip(rooms / np.maximum(gross, 1e-9), 0.0, 1.0)
        cap = int(round(capacity))
        buffers = np.arange(0, max(int(0.4 * cap), 1) + 1)
        shows = rng.binomial((cap + buffers)[:, None], show[None, :])
        cost = (walk * np.maximum(shows - cap, 0) + spoil * np.maximum(cap - shows, 0)).mean(axis=1)
        best = int(buffers[np.argmin(cost)])
        # Overbooking is pointless beyond the reservations that could plausibly arrive.
        reachable = int(max(np.ceil(np.percentile(gross, 90)) - cap, 0))
        recommended = min(best, reachable)
        return {
            "expected_show_rate": round(float(show.mean()), 4),
            "optimal_buffer_if_demand": best,
            "recommended_buffer": recommended,
            "walk_probability": round(float((shows[recommended] > cap).mean()), 4),
            "prob_demand_exceeds_capacity": round(float((rooms > cap).mean()), 4),
            "expected_cost": round(float(cost[recommended]), 2),
            "cost_curve": {"buffer": buffers.tolist(), "cost": _round(cost)},
        }

    def forecast(self, start_date: str | None = None, end_date: str | None = None,
                 segment: str | None = None, lead_time: int | None = None,
                 walk_cost: float | None = None, spoil_cost: float | None = None,
                 group_size: int = 0) -> dict[str, Any]:
        """Quantiles of rooms and revenue at arrival, or of pickup within a lead bucket."""
        idx = self._segments(segment)
        walk = float(self.settings["overbooking"]["walk_cost"] if walk_cost is None else walk_cost)
        spoil = float(self.settings["overbooking"]["spoil_cost"] if spoil_cost is None else spoil_cost)
        if walk <= 0 or spoil <= 0 or group_size < 0:
            raise ValueError("costs must be positive and group_size non-negative")

        def work() -> dict[str, Any]:
            data, kalman, posterior = self._require_model()
            asof = kalman.asof_index
            first = asof + 1 if not start_date else self._date_index(start_date)
            last = first + 29 if not end_date else self._date_index(end_date)
            if last < first:
                raise ValueError("end_date is before start_date")
            rows = np.arange(max(first, asof + 1), min(last, data.n_dates - 1) + 1)
            if not rows.size:
                raise ValueError(f"no future stay dates in range: data covers "
                                 f"{data.dates[asof + 1]} to {data.dates[-1]}")
            arr, can, adr = self._draws(data, kalman, posterior, rows)
            full = self._outcomes(data, asof, rows, arr, can, adr)
            bucket = None
            if lead_time is not None:
                buckets = self.buckets
                b = buckets.index_of_lead(int(lead_time))
                bucket = {"lead_low": int(buckets.low[b]), "lead_high": int(buckets.high[b])}
                rooms = arr[..., b] - can[..., b]
                rate = adr[..., b]
                revenue = rooms * rate
            else:
                rooms, revenue, rate = full["rooms"], full["revenue"], full["adr"]

            q_rooms, q_rev = quantile_summary(rooms), quantile_summary(revenue)
            mean_rate = rate.mean(axis=0)
            p_rooms = quantile_summary(aggregate_property(rooms))
            p_rev = quantile_summary(aggregate_property(revenue))
            otb = data.otb_at_asof(asof)[rows]
            dates = data.dates[rows].astype(str)

            def pick(summary: dict[str, np.ndarray], at: Any) -> dict[str, float]:
                return {k: round(float(v[at]), 2) for k, v in summary.items()}

            records = [{
                "stay_date": str(dates[i]), "segment": SEGMENTS[j],
                "rooms_on_books": float(otb[i, j]), "room_nights": pick(q_rooms, (i, j)),
                "revenue": pick(q_rev, (i, j)), "expected_adr": round(float(mean_rate[i, j]), 2),
            } for i in range(len(rows)) for j in idx]

            rng = np.random.default_rng(11)
            total_rooms = aggregate_property(full["rooms"])
            total_gross = aggregate_property(full["gross"])
            total_rev = aggregate_property(full["revenue"])
            property_rows = []
            for i, row in enumerate(rows):
                cap = float(data.capacity[row])
                item: dict[str, Any] = {
                    "stay_date": str(dates[i]), "capacity": cap,
                    "rooms_on_books": float(otb[i].sum()), "room_nights": pick(p_rooms, i),
                    "revenue": pick(p_rev, i),
                    "overbooking": self._overbooking(total_rooms[:, i], total_gross[:, i], cap,
                                                     walk, spoil, rng),
                }
                if group_size:
                    demand = total_rooms[:, i]
                    displaced = (np.maximum(demand + group_size - cap, 0)
                                 - np.maximum(demand - cap, 0))
                    day_rate = total_rev[:, i] / np.maximum(demand, 1e-9)
                    item["displacement"] = {
                        "group_size": group_size,
                        "expected_rooms_displaced": round(float(displaced.mean()), 2),
                        "minimum_group_adr": round(float((displaced * day_rate).mean() / group_size), 2),
                    }
                property_rows.append(item)

            window = quantile_summary(aggregate_property(rooms).sum(axis=1))
            window_rev = quantile_summary(aggregate_property(revenue).sum(axis=1))
            return {
                "as_of_date": str(data.asof_date), "lead_bucket": bucket, "draws": int(rooms.shape[0]),
                "records": records, "property": property_rows,
                "window_total": {"room_nights": {k: round(float(v), 1) for k, v in window.items()},
                                 "revenue": {k: round(float(v), 0) for k, v in window_rev.items()}},
                "waterfall": {
                    "on_books": round(float((otb * data.adr_on_books(asof)[rows]).sum()), 0),
                    "future_bookings": round(float((arr * adr).sum(axis=(1, 2, 3)).mean()), 0),
                    "cancellations": round(float(
                        (arr * adr).sum(axis=(1, 2, 3)).mean()
                        + (otb * data.adr_on_books(asof)[rows]).sum()
                        - total_rev.sum(axis=1).mean()), 0) * -1,
                    "expected_revenue": round(float(total_rev.sum(axis=1).mean()), 0),
                },
            }

        return COMPUTE.run(work)

    # ------------------------------------------------------------------ scenarios
    def simulate_break(self, break_type: str, start_date: str, duration_days: int = 30,
                       view_end: str | None = None) -> dict[str, Any]:
        """Counterfactual: switch one flag on (or off) and compare posterior predictives.

        Uses the Bayesian model alone, because the Kalman filter has no scenario inputs.
        """
        if break_type not in SCENARIOS:
            raise ValueError(f"break_type must be one of {sorted(SCENARIOS)}")
        if not 1 <= duration_days <= 365:
            raise ValueError("duration_days must be between 1 and 365")

        def work() -> dict[str, Any]:
            data, kalman, posterior = self._require_model()
            asof = kalman.asof_index
            start = max(self._date_index(start_date), asof + 1)
            end = start + duration_days - 1 if not view_end else self._date_index(view_end)
            rows = np.arange(start, min(end, data.n_dates - 1) + 1)
            if not rows.size:
                raise ValueError("scenario window has no future stay dates")
            affected = rows < self._date_index(start_date) + duration_days
            base_flags = {"event": data.event[rows].copy(), "renovation": data.renovation[rows].copy(),
                          "competitor": data.competitor[rows].copy()}
            key = SCENARIOS[break_type]
            without = {k: v.copy() for k, v in base_flags.items()}
            scenario = {k: v.copy() for k, v in base_flags.items()}
            without[key][affected] = 0.0
            scenario[key][affected] = 1.0
            result: dict[str, Any] = {
                "break_type": break_type, "stay_dates": data.dates[rows].astype(str).tolist(),
                "affected": affected.tolist(),
            }
            capacity = {"baseline": data.capacity[rows].astype(float),
                        "scenario": data.capacity[rows].astype(float)}
            if break_type == "renovation":
                full = float(self.data_config["capacity"])
                capacity["baseline"] = np.where(affected, full, capacity["baseline"])
                capacity["scenario"] = np.where(affected, np.round(full * 0.7), capacity["scenario"])
            totals = {}
            for name, flags in (("baseline", without), ("scenario", scenario)):
                arr, can, adr = self._draws(data, kalman, posterior, rows, flags=flags, blend=False)
                out = self._outcomes(data, asof, rows, arr, can, adr)
                rooms = aggregate_property(out["rooms"])
                revenue = aggregate_property(out["revenue"])
                q_r, q_v = quantile_summary(rooms), quantile_summary(revenue)
                result[name] = {
                    "capacity": _round(capacity[name]),
                    "room_nights": {k: _round(v) for k, v in q_r.items()},
                    "revenue": {k: _round(v, 0) for k, v in q_v.items()},
                    "prob_over_capacity": _round((rooms > capacity[name][None]).mean(axis=0), 4),
                }
                totals[name] = (rooms[:, affected].sum(axis=1), revenue[:, affected].sum(axis=1))
            result["impact"] = {
                label: {f"p{q}": round(float(np.percentile(totals["scenario"][i], q)
                                             - np.percentile(totals["baseline"][i], q)), 1)
                        for q in (50, 90)}
                for i, label in enumerate(("room_nights", "revenue"))}
            return result

        return COMPUTE.run(work)
