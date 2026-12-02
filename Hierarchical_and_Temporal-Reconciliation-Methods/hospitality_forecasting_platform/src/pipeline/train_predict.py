"""End-to-end orchestrator: simulate, unconstrain, train, blend, reconcile, evaluate, save.

Run:  python -m src.pipeline.train_predict [--n-days 1460] [--capacity 250] [--cpu]
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import settings
from src.data.simulator import simulate
from src.data.unconstraining import unconstrain
from src.features.engineering import FEATURE_NAMES, Store, build_features, open_mask
from src.models.deep_forecaster import DeepDemand
from src.models.ensemble import blend_weights, residuals_by_band
from src.models.gbm_forecaster import LGBDemand, XGBDemand, XGBRate
from src.pipeline.flow import build_flow
from src.reconciliation import hierarchy as H
from src.reconciliation.mint import METHODS, reconcile_pickup, shrinkage_covariance
from src.reconciliation.volume_rate import coherence_audit, volume_rate
from src.utils import gpu_utils

log = logging.getLogger("hfp.pipeline")
MODEL_NAMES = ["xgboost", "lightgbm", "deep"]
FAST_OVERRIDES = {"xgboost": dict(n_estimators=120, learning_rate=0.08),
                  "lightgbm": dict(n_estimators=120, learning_rate=0.08),
                  "deep": dict(epochs=3),
                  "adr": dict(n_estimators=100, learning_rate=0.08)}


def make_pairs(origins, last_date: int, max_horizon: int):
    """All (origin, horizon) pairs whose stay date is on or before last_date."""
    o, h = np.meshgrid(np.asarray(origins), np.arange(1, max_horizon + 1), indexing="ij")
    o, h = o.ravel(), h.ravel()
    keep = o + h <= last_date
    return o[keep], h[keep]


def pickup_targets(store: Store, o, h):
    """Remaining unconstrained pickup [P, 21] for historical stay dates (zero for closed nodes)."""
    t = o + h
    return np.maximum(store.unc[t, :, 0] - store.obs[t, :, h], 0.0) * open_mask(h)


class Ensemble:
    """The three demand models plus the ADR model, trained on one cut of history."""

    def __init__(self, devices: dict, fast: bool):
        over = FAST_OVERRIDES if fast else {k: {} for k in FAST_OVERRIDES}
        self.demand = [XGBDemand(devices["xgboost"], **over["xgboost"]),
                       LGBDemand(devices["lightgbm"], **over["lightgbm"]),
                       DeepDemand(gpu_utils.get_device(devices["deep"] == "cuda"), **over["deep"])]
        self.adr = XGBRate(devices["xgboost"], **over["adr"])
        self.seconds = {}

    def fit(self, store: Store, cut: int):
        """Train on stay dates up to and including `cut`."""
        origins = np.arange(settings.FIRST_ORIGIN, cut, settings.TRAIN_ORIGIN_STEP)
        o, h = make_pairs(origins, cut, settings.MAX_HORIZON)
        x = build_features(store, o, h).reshape(-1, len(FEATURE_NAMES))
        mask = open_mask(h).ravel()
        y = pickup_targets(store, o, h).ravel()
        for model in self.demand:
            start = time.time()
            model.fit(x[mask], y[mask])
            self.seconds[model.name] = round(time.time() - start, 2)
        t = o + h
        rooms = (store.obs[t, :, 0] - store.obs[t, :, h]).ravel()
        money = (store.obs_rev[t, :, 0] - store.obs_rev[t, :, h]).ravel()
        priced = mask & (rooms >= 1.0)
        start = time.time()
        self.adr.fit(x[priced], money[priced] / rooms[priced], rooms[priced])
        self.seconds["adr"] = round(time.time() - start, 2)
        return self

    def predict(self, store: Store, o, h):
        """Returns (per-model pickup [3, P, 21], ADR [P, 21])."""
        x = build_features(store, o, h)
        flat = x.reshape(-1, len(FEATURE_NAMES))
        mask = open_mask(h)
        pickup = np.stack([m.predict(flat).reshape(x.shape[:2]) * mask for m in self.demand])
        adr = self.adr.predict(flat).reshape(x.shape[:2])
        return pickup, adr


def out_of_fold(store: Store, test_start: int, devices: dict, fast: bool, progress):
    preds, actual, horizons = [], [], []
    for i, offset in enumerate(settings.FOLD_OFFSETS):
        cut = test_start - offset
        progress(f"rolling-origin fold {i + 1}/{len(settings.FOLD_OFFSETS)}")
        ensemble = Ensemble(devices, fast).fit(store, cut)
        origins = np.arange(cut, cut + settings.FOLD_LENGTH, 7)
        o, h = make_pairs(origins, test_start, settings.MAX_HORIZON)
        preds.append(ensemble.predict(store, o, h)[0])
        actual.append(pickup_targets(store, o, h))
        horizons.append(h)
    return np.concatenate(preds, axis=1), np.concatenate(actual), np.concatenate(horizons)


def topdown_proportions(store: Store, cut: int) -> list:
    """Historical share of each open bottom node in total remaining pickup, per band."""
    o, h = make_pairs(np.arange(settings.FIRST_ORIGIN, cut, 7), cut, settings.MAX_HORIZON)
    pickup = pickup_targets(store, o, h)[:, -H.N_BOTTOM:]
    out = []
    for lo, hi in settings.HORIZON_BANDS:
        _, cols, _ = H.open_structure(lo)
        total = pickup[(h >= lo) & (h <= hi)][:, cols].sum(axis=0)
        out.append(total / total.sum())
    return out


def assemble(store: Store, o, h, base_pickup, adr, method, covariances, proportions):
    """Final room nights, revenue and ADR [21, P] = on-the-books + forecast pickup."""
    t = o + h
    otb, otb_rev = store.obs[t, :, h], store.obs_rev[t, :, h]
    if method == "base":                       # incoherent: every node forecast on its own
        rn = (otb + base_pickup).T
        rev = (otb_rev + base_pickup * adr).T
        return rn, rev, rev / np.maximum(rn, 1e-4)
    pickup = reconcile_pickup(base_pickup, h, method, covariances, proportions)
    bottom = slice(H.N_NODES - H.N_BOTTOM, H.N_NODES)
    bottom_rn = otb[:, bottom] + pickup[:, bottom]
    bottom_rev = otb_rev[:, bottom] + pickup[:, bottom] * adr[:, bottom]
    return volume_rate(bottom_rn.T, bottom_rev.T)


def accuracy(actual: np.ndarray, forecast: np.ndarray) -> dict:
    error = forecast - actual
    nonzero = actual >= 1.0
    return {
        "wape": float(np.abs(error).sum() / max(np.abs(actual).sum(), 1e-9) * 100),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mape": float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if nonzero.any() else None,
        "mape_excluded_cells": int((~nonzero).sum()),
        "n": int(actual.size),
    }


def evaluate(store: Store, o, h, model_pickup, weights, adr, covariances, proportions) -> dict:
    """Out-of-sample accuracy against the simulator's true unconstrained demand."""
    panel, t = store.panel, o + h
    true_rn = _node_totals(panel.demand)[t].T
    true_rev = _node_totals(panel.demand_rev)[t].T
    base_pickup = np.tensordot(weights, model_pickup, axes=1)

    table, audits, finals, outputs = [], {}, {}, {}
    for method in ("base", *METHODS):
        rn, rev, rate = assemble(store, o, h, base_pickup, adr, method, covariances, proportions)
        finals[method], outputs[method] = rn, (rn, rev, rate)
        audits[method] = coherence_audit(rn, rev, rate)
        for level, name in [*H.LEVEL_NAMES.items(), (None, "All nodes")]:
            rows = slice(None) if level is None else H.NODE_LEVEL == level
            for target, truth, pred in (("room_nights", true_rn, rn), ("revenue", true_rev, rev)):
                table.append({"method": method, "level": name, "target": target,
                              **accuracy(truth[rows], pred[rows])})

    otb = store.obs[t, :, h]
    mask = open_mask(h)
    models = []
    candidates = {name: otb + model_pickup[i] for i, name in enumerate(MODEL_NAMES)}
    candidates["ensemble"] = otb + base_pickup
    candidates["additive_pickup_baseline"] = otb + build_features(store, o, h)[
        :, :, FEATURE_NAMES.index("exp_pickup")] * mask
    latest = t - 7 * np.ceil(h / 7).astype(int)
    candidates["seasonal_naive"] = store.unc[latest, :, 0]
    for name, pred in candidates.items():
        models.append({"model": name, **accuracy(true_rn.T[mask], pred[mask])})

    node_rows = [{"node": node, **{m: accuracy(true_rn[i], finals[m][i])["wape"] for m in finals}}
                 for i, node in enumerate(H.NODE_NAMES)]
    metrics = {"levels": table, "models_open_cells": models, "node_wape": node_rows,
               "coherence": audits, "test_pairs": int(len(o))}
    return metrics, candidates, outputs


def _node_totals(by_segment: np.ndarray) -> np.ndarray:
    """[D, 4, L] -> final totals per node [D, 21]."""
    buckets = np.stack([by_segment[:, :, lo:hi + 1].sum(-1) for lo, hi in settings.BUCKET_BOUNDS], axis=-1)
    segments = buckets.sum(-1)
    return np.concatenate([segments.sum(1, keepdims=True), segments,
                           buckets.reshape(len(buckets), -1)], axis=1)


def unconstraining_report(panel, restated) -> dict:
    """How close censored and EM-restated values are to true demand, on censored cells only."""
    def buckets(x):
        return np.stack([x[:, :, lo:hi + 1].sum(-1) for lo, hi in settings.BUCKET_BOUNDS], axis=-1)

    n = panel.n_hist
    truth, observed, em = buckets(panel.demand[:n]), buckets(panel.booked[:n]), buckets(restated.booked)
    mask = np.broadcast_to(restated.censored[:, None, :], truth.shape)
    return {
        "sellout_dates": int((panel.sellout_lead[:n] >= 0).sum()),
        "censored_cells": int(mask.sum()),
        "censored_mae": float(np.abs(observed - truth)[mask].mean()) if mask.any() else 0.0,
        "em_mae": float(np.abs(em - truth)[mask].mean()) if mask.any() else 0.0,
        "censored_bias": float((observed - truth)[mask].mean()) if mask.any() else 0.0,
        "em_bias": float((em - truth)[mask].mean()) if mask.any() else 0.0,
        "em_iterations": restated.iterations,
    }


def _publish(staging: Path, target: Path):
    """Move finished files into place; meta.json goes last so readers see a complete set."""
    files = sorted(staging.iterdir(), key=lambda p: p.name == "meta.json")
    for f in files:
        os.replace(f, target / f.name)
    shutil.rmtree(staging)


def run(n_days: int = settings.N_DAYS, capacity: int = settings.CAPACITY,
        horizon_days: int = settings.MAX_HORIZON, use_gpu: bool = True, seed: int = settings.SEED,
        artifact_dir: Path | None = None, fast: bool = False, progress=None) -> dict:
    started = time.time()
    progress = progress or (lambda message: log.info(message))
    if not settings.MIN_DAYS <= n_days <= settings.MAX_DAYS:
        raise ValueError(f"n_days must be in [{settings.MIN_DAYS}, {settings.MAX_DAYS}]")
    if not 1 <= horizon_days <= settings.MAX_HORIZON:
        raise ValueError(f"horizon_days must be in [1, {settings.MAX_HORIZON}]")
    target = Path(artifact_dir or settings.ARTIFACT_DIR)
    staging = target / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    gpu_utils.set_seed(seed)
    device = settings.detect_device(use_gpu)
    devices = {"xgboost": device, "deep": device, "lightgbm": gpu_utils.lightgbm_device(use_gpu),
               "linear_algebra": device}
    progress(f"devices: {devices}")

    progress("simulating booking curves")
    panel = simulate(n_days=n_days, capacity=capacity, seed=seed)
    n = panel.n_hist
    test_origins = np.arange(n - settings.TEST_WINDOW, n - settings.TEST_WINDOW // 2,
                             settings.TEST_ORIGIN_STEP)
    test_start = int(test_origins[0])
    torch_device = gpu_utils.get_device(use_gpu)

    progress("EM unconstraining")
    restated = unconstrain(panel, fit_end=test_start, device=torch_device)
    store = Store.build(panel, restated)

    oof_models, oof_actual, oof_h = out_of_fold(store, test_start, devices, fast, progress)
    open_cells = open_mask(oof_h)
    weights = blend_weights(oof_models[:, open_cells].T, oof_actual[open_cells])
    oof_blend = np.tensordot(weights, oof_models, axes=1)

    progress("estimating residual covariance (Ledoit-Wolf)")
    covariances, shrinkage, counts = [], [], []
    for residuals in residuals_by_band(oof_h, oof_actual, oof_blend):
        w, lam = shrinkage_covariance(residuals)
        covariances.append(w)
        shrinkage.append(lam)
        counts.append(len(residuals))

    progress("out-of-sample evaluation")
    ensemble = Ensemble(devices, fast).fit(store, test_start)
    o, h = make_pairs(test_origins, n - 1, settings.MAX_HORIZON)
    model_pickup, adr = ensemble.predict(store, o, h)
    proportions = topdown_proportions(store, test_start)
    metrics, candidates, outputs = evaluate(store, o, h, model_pickup, weights, adr, covariances,
                                            proportions)
    flow = build_flow(store, restated, o, h, candidates, outputs, _node_totals(panel.demand),
                      _node_totals(panel.demand_rev))
    metrics["unconstraining"] = unconstraining_report(panel, restated)

    progress("training production models on full history")
    restated_all = unconstrain(panel, device=torch_device)
    store_all = Store.build(panel, restated_all)
    final = Ensemble(devices, fast).fit(store_all, n - 1)
    horizons = np.arange(1, horizon_days + 1)
    origins = np.full_like(horizons, n - 1)
    future_pickup, future_adr = final.predict(store_all, origins, horizons)
    base_pickup = np.tensordot(weights, future_pickup, axes=1)
    t = origins + horizons

    progress("saving artifacts")
    truth = _node_totals(panel.demand[:n])
    np.savez_compressed(
        staging / "forecast.npz", horizons=horizons, stay_dates=panel.dates[t].astype(str),
        base_pickup=base_pickup, adr=future_adr, otb=store_all.obs[t, :, horizons],
        otb_rev=store_all.obs_rev[t, :, horizons], history_dates=panel.dates[:n].astype(str),
        history_booked=store_all.obs[:n, :, 0], history_unconstrained=store_all.unc[:n, :, 0],
        history_revenue=store_all.obs_rev[:n, :, 0], history_true=truth,
        history_sellout=panel.sellout_lead[:n] >= 0)
    proportions_all = topdown_proportions(store_all, n - 1)
    np.savez_compressed(
        staging / "covariance.npz",
        **{f"w{i}": w for i, w in enumerate(covariances)},
        **{f"p{i}": p for i, p in enumerate(proportions_all)})
    for model in final.demand:
        suffix = {"xgboost": "json", "lightgbm": "txt", "deep": "pt"}[model.name]
        model.save(staging / f"model_{model.name}.{suffix}")
    final.adr.save(staging / "model_adr.json")
    (staging / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (staging / "flow.json").write_text(json.dumps(flow))

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_days": n_days, "capacity": capacity, "horizon_days": horizon_days, "seed": seed,
        "fast_mode": fast, "forecast_origin": str(panel.dates[n - 1]), "devices": devices,
        "blend_weights": dict(zip(MODEL_NAMES, np.round(weights, 4).tolist())),
        "covariance": {"shrinkage": shrinkage, "residual_samples": counts,
                       "bands": settings.HORIZON_BANDS},
        "fit_seconds": final.seconds, "peak_cuda_memory_gb": gpu_utils.peak_memory_gb(),
        "training_seconds": round(time.time() - started, 1),
    }
    (staging / "meta.json").write_text(json.dumps(meta, indent=2))
    _publish(staging, target)
    progress(f"done in {meta['training_seconds']}s")
    return {"meta": meta, "metrics": metrics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-days", type=int, default=settings.N_DAYS)
    parser.add_argument("--capacity", type=int, default=settings.CAPACITY)
    parser.add_argument("--horizon-days", type=int, default=settings.MAX_HORIZON)
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    parser.add_argument("--fast", action="store_true", help="small models, for smoke tests")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)
    result = run(args.n_days, args.capacity, args.horizon_days, not args.cpu, fast=args.fast)
    rows = [r for r in result["metrics"]["levels"] if r["target"] == "room_nights"]
    for r in rows:
        print(f"{r['method']:10s} {r['level']:20s} WAPE {r['wape']:6.2f}%  RMSE {r['rmse']:7.2f}")


if __name__ == "__main__":
    main()
