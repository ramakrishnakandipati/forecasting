"""Run every model through the same flow and write assets/model_comparison.json.

    python presentation/analyze_models.py          # includes NUTS (use a GPU)
    python presentation/analyze_models.py --no-nuts
    python presentation/analyze_models.py --examples-only   # keep the stored backtest
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from src.data.generator import SEGMENTS, PaceData, generate_pace_data  # noqa: E402
from src.models import dlm_kalman as kf  # noqa: E402
from src.models.bayesian_hmc import fit_bayesian, make_buckets, predict  # noqa: E402
from src.models.ensemble_reconcile import blend_draws, finalise, kalman_weight  # noqa: E402
from src.pipeline.flow import select_examples  # noqa: E402
from src.utils.config import load_settings  # noqa: E402
from src.utils.metrics import evaluate_samples, mae, wape  # noqa: E402

BANDS = (("1-7 days", 1, 7), ("8-14 days", 8, 14), ("15-30 days", 15, 30))
SETTINGS = load_settings()


def truth(data: PaceData, buckets, origin: int, rows: np.ndarray) -> dict[str, np.ndarray]:
    future = ~data.observed_mask(origin)[rows]
    arr = (data.arrivals[rows] * future[:, None, :]) @ buckets.matrix
    can = (data.cancels[rows] * future[:, None, :]) @ buckets.matrix
    value = (data.arrivals[rows] * data.adr[rows] * future[:, None, :]) @ buckets.matrix
    out = finalise(data.otb_at_asof(origin)[rows], data.adr_on_books(origin)[rows], arr[None],
                   can[None], (value / np.maximum(arr, 1))[None])
    return {k: v[0] for k, v in out.items()}


def run_origin(data: PaceData, buckets, origin: int, rows: np.ndarray, nuts: bool,
               timings: dict[str, list], diagnostics: list) -> dict[str, dict[str, np.ndarray]]:
    """Per model: rooms, revenue and gross draws (draws, dates, segments)."""
    otb = data.otb_at_asof(origin)[rows]
    otb_adr = data.adr_on_books(origin)[rows]
    final = data.otb[:, :, -1]

    def clock(name: str, fn):
        start = time.perf_counter()
        result = fn()
        timings.setdefault(name, []).append(time.perf_counter() - start)
        return result

    def point(rooms: np.ndarray) -> dict[str, np.ndarray]:
        return {"rooms": rooms[None], "revenue": (rooms * otb_adr)[None], "gross": rooms[None]}

    # Seasonal naive: the latest completed stay date with the same weekday.
    naive = np.stack([final[t - 7 * int(np.ceil((t - origin) / 7))] for t in rows])
    history = np.arange(origin + 1)
    pickup = []
    for i, t in enumerate(rows):
        same = history[data.dow[history] == data.dow[t]]
        step = data.last_step(origin)[t]
        pickup.append(np.maximum(otb[i] + (final[same] - data.otb[same, :, step]).mean(0), 0))
    out = {"Seasonal naive": point(naive), "Additive pickup": point(np.stack(pickup))}

    kalman = clock("Kalman filter", lambda: kf.fit_kalman(data, SETTINGS["kalman"], asof_index=origin))
    posteriors = {"SVI": clock("Bayesian SVI", lambda: fit_bayesian(
        data, buckets, SETTINGS["bayes"], "svi", asof_index=origin, seed=origin))}
    if nuts:
        posteriors["NUTS"] = clock("Bayesian NUTS", lambda: fit_bayesian(
            data, buckets, SETTINGS["bayes"], "nuts", asof_index=origin, seed=origin))
        diagnostics.append({k: posteriors["NUTS"].diagnostics[k]
                            for k in ("divergences", "max_r_hat", "min_n_eff")})

    weight = kalman_weight(buckets.mid, SETTINGS["blend"]["lead_cutoff"], SETTINGS["blend"]["width"])
    for mode, posterior in posteriors.items():
        arr, can, adr = predict(posterior, data, buckets, rows, asof_index=origin, seed=7)
        k_arr, k_can = kf.sample_future_counts(kalman, data, rows, arr.shape[0], seed=8)
        k_arr, k_can = k_arr @ buckets.matrix, k_can @ buckets.matrix
        if mode == "SVI":
            out["Kalman filter"] = finalise(otb, otb_adr, k_arr, k_can, adr)
        out[f"Bayesian {mode}"] = finalise(otb, otb_adr, arr, can, adr)
        out[f"Blend ({mode})"] = finalise(otb, otb_adr, blend_draws(k_arr, arr, weight),
                                          blend_draws(k_can, can, weight), adr)
    return out


def score(draws: dict[str, np.ndarray], actual: dict[str, np.ndarray], capacity: np.ndarray,
          horizon: np.ndarray) -> dict:
    rooms, revenue = draws["rooms"], draws["revenue"]
    y, rev = actual["rooms"], actual["revenue"]
    probabilistic = rooms.shape[0] > 1
    point = np.median(rooms, axis=0)
    result: dict = {"probabilistic": probabilistic}
    for level, d, a, p in (("segment", rooms.reshape(rooms.shape[0], -1), y.ravel(), point.ravel()),
                           ("property", rooms.sum(-1), y.sum(-1), np.median(rooms.sum(-1), 0))):
        full = evaluate_samples(d, a)
        if not probabilistic:
            full = {"wape": full["wape"], "mae": full["mae"], "crps": full["crps"]}
        full["bias"] = float((p - a).sum() / a.sum())
        result[level] = full
    total, total_true = revenue.sum(-1), rev.sum(-1)
    mid = np.median(total, 0)
    result["revenue"] = {"wape": wape(total_true, mid), "mae": mae(total_true, mid),
                         "bias": float((mid - total_true).sum() / total_true.sum())}
    if probabilistic:
        full = evaluate_samples(total, total_true)
        result["revenue"].update(crps=full["crps"], coverage_90=full["coverage_90"])
    over = (rooms.sum(-1) > capacity).mean(0)
    happened = (y.sum(-1) > capacity).astype(float)
    result["operations"] = {"capacity_brier": float(np.mean((over - happened) ** 2))}
    if probabilistic:
        show = (rooms.sum(-1) / np.maximum(draws["gross"].sum(-1), 1e-9)).mean(0)
        true_show = y.sum(-1) / np.maximum(actual["gross"].sum(-1), 1e-9)
        result["operations"]["show_rate_mae"] = mae(true_show, show)
    result["by_horizon"] = {
        name: wape(y.sum(-1)[(horizon >= lo) & (horizon <= hi)],
                   np.median(rooms.sum(-1), 0)[(horizon >= lo) & (horizon <= hi)])
        for name, lo, hi in BANDS}
    result["by_segment"] = {s: wape(y[:, i], point[:, i]) for i, s in enumerate(SEGMENTS)}
    return result


def main() -> None:
    nuts = "--no-nuts" not in sys.argv
    examples_only = "--examples-only" in sys.argv
    out = HERE / "assets" / "model_comparison.json"
    data = generate_pace_data(SETTINGS["data"])
    buckets = make_buckets(SETTINGS["bayes"]["lead_edges"], data.max_lead)
    horizon_days = int(SETTINGS["backtest"]["horizon"])
    timings: dict[str, list] = {}
    diagnostics: list = []

    parts: dict[str, list] = {}
    actuals, capacity, horizon, origins = [], [], [], []
    for k in range(0 if examples_only else int(SETTINGS["backtest"]["n_origins"]), 0, -1):
        origin = data.asof_index - k * horizon_days
        rows = np.arange(origin + 1, origin + 1 + horizon_days)
        print("backtest origin", data.dates[origin], flush=True)
        for name, draws in run_origin(data, buckets, origin, rows, nuts, timings, diagnostics).items():
            parts.setdefault(name, []).append(draws)
        actuals.append(truth(data, buckets, origin, rows))
        capacity.append(data.capacity[rows])
        horizon.append(rows - origin)
        origins.append(str(data.dates[origin]))
    if examples_only:
        stored = json.loads(out.read_text(encoding="utf-8"))
        models, origins = stored["models"], stored["origins"]
        timings_mean, diagnostics = stored["fit_seconds"], stored["nuts_diagnostics"][:len(origins)]
    else:
        actual = {k: np.concatenate([a[k] for a in actuals]) for k in actuals[0]}
        capacity_all, horizon_all = np.concatenate(capacity), np.concatenate(horizon)
        models = {name: score({k: np.concatenate([p[k] for p in chunk], axis=1)
                               for k in ("rooms", "revenue", "gross")}, actual, capacity_all, horizon_all)
                  for name, chunk in parts.items()}

        timings_mean = {k: float(np.mean(v)) for k, v in timings.items()}

    # Use the same two dates as the app's flow tab when its metrics file exists.
    flow_file = HERE.parent / "outputs" / "flow_metrics.json"
    if flow_file.exists():
        flow = json.loads(flow_file.read_text(encoding="utf-8"))["examples"]
        chosen = {k: int((np.datetime64(e["stay_date"]) - data.dates[0]).astype(int)) for k, e in flow.items()}
    else:
        chosen = select_examples(data)
    examples = {}
    for key, t in chosen.items():
        origin = t - {"A": 7, "B": 30}[key]
        rows = np.array([t])
        print("example", key, data.dates[t], flush=True)
        runs = run_origin(data, buckets, origin, rows, nuts, {}, diagnostics)
        real = truth(data, buckets, origin, rows)
        examples[key] = {
            "stay_date": str(data.dates[t]), "actual_rooms": float(real["rooms"].sum()),
            "actual_revenue": float(real["revenue"].sum()),
            "models": {name: {
                "rooms": float(np.median(d["rooms"].sum(-1))),
                "revenue": float(np.median(d["revenue"].sum(-1))),
                "segment_wape": wape(real["rooms"][0], np.median(d["rooms"][:, 0], 0)),
            } for name, d in runs.items()}}

    result = {
        "backend": jax.default_backend(), "origins": origins, "horizon_days": horizon_days,
        "models": models, "examples": examples,
        "fit_seconds": timings_mean,
        "nuts_diagnostics": diagnostics,
    }
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name, m in models.items():
        print(f"{name:16s} seg {m['segment']['wape']:.4f} prop {m['property']['wape']:.4f} "
              f"crps {m['property']['crps']:.2f} rev {m['revenue']['wape']:.4f}")


if __name__ == "__main__":
    main()
