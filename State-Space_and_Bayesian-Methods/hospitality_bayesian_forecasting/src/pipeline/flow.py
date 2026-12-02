"""Stage-by-stage trace of two out-of-sample stay dates.

Each example is refitted at its own forecast origin, so nothing after the origin is used.
Examples are chosen from final demand alone, never from forecast errors.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.data.generator import SEGMENTS, PaceData
from src.models import dlm_kalman as kf
from src.models.bayesian_hmc import Buckets, fit_bayesian, predict
from src.models.ensemble_reconcile import (aggregate_property, blend_draws, finalise,
                                           kalman_weight, quantile_summary)
from src.utils.metrics import crps_ensemble, wape

EXAMPLES: dict[str, dict[str, Any]] = {
    "A": {"title": "Peak date", "horizon": 7,
          "rule": "Highest final demand among the last 60 completed stay dates."},
    "B": {"title": "Typical date", "horizon": 30,
          "rule": "Median final demand among the last 60 completed stay dates."},
}
GROUP_SIZE = 20
Overbook = Callable[[np.ndarray, np.ndarray, float, float, float, np.random.Generator], dict]


def select_examples(data: PaceData) -> dict[str, int]:
    pool = np.arange(max(data.asof_index - 59, 0), data.asof_index + 1)
    demand = data.otb[pool, :, -1].sum(axis=1)
    order = pool[np.argsort(demand, kind="stable")]
    return {"A": int(order[-1]), "B": int(order[len(order) // 2])}


def _r(value: Any, digits: int = 2) -> Any:
    return np.round(np.asarray(value, float), digits).tolist()


def _score(draws: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """draws (D, segments) of final rooms against actual rooms per segment."""
    total = aggregate_property(draws)
    low, mid, high = np.percentile(total, [10, 50, 90])
    return {
        "property_p10": round(float(low), 1), "property_p50": round(float(mid), 1),
        "property_p90": round(float(high), 1),
        "property_error": round(float(mid - actual.sum()), 1),
        "segment_wape": round(wape(actual, np.median(draws, axis=0)), 4),
        "segment_crps": round(crps_ensemble(draws, actual), 3),
        "actual_in_80": bool(low <= actual.sum() <= high),
    }


def trace_example(data: PaceData, settings: dict[str, Any], buckets: Buckets, key: str, t: int,
                  overbook: Overbook) -> dict[str, Any]:
    horizon = EXAMPLES[key]["horizon"]
    origin = t - horizon
    rows = np.array([t])
    kalman = kf.fit_kalman(data, settings["kalman"], asof_index=origin)
    posterior = fit_bayesian(data, buckets, settings["bayes"], "svi", asof_index=origin, seed=t)

    actual = data.otb[t, :, -1]
    otb = data.otb_at_asof(origin)[rows]
    otb_adr = data.adr_on_books(origin)[rows]
    future = ~data.observed_mask(origin)[t]
    true_arr = ((data.arrivals[t] * future) @ buckets.matrix)[None, None]
    true_can = ((data.cancels[t] * future) @ buckets.matrix)[None, None]
    value = (data.arrivals[t] * data.adr[t] * future) @ buckets.matrix
    true_adr = (value / np.maximum(true_arr[0, 0], 1))[None, None]
    truth = {k: v[0, 0] for k, v in finalise(otb, otb_adr, true_arr, true_can, true_adr).items()}

    b_arr, b_can, adr = predict(posterior, data, buckets, rows, asof_index=origin, seed=7)
    n_draws = b_arr.shape[0]
    k_arr, k_can = kf.sample_future_counts(kalman, data, rows, n_draws, seed=8)
    k_arr, k_can = k_arr @ buckets.matrix, k_can @ buckets.matrix
    weight = kalman_weight(buckets.mid, settings["blend"]["lead_cutoff"], settings["blend"]["width"])
    arr, can = blend_draws(k_arr, b_arr, weight), blend_draws(k_can, b_can, weight)
    outs = {name: finalise(otb, otb_adr, a, c, adr)
            for name, a, c in (("kalman", k_arr, k_can), ("bayes", b_arr, b_can), ("blend", arr, can))}
    rooms = {name: out["rooms"][:, 0] for name, out in outs.items()}  # (D, M)

    # Additive pickup: on books now plus the average past pickup for this weekday and lead.
    history = np.arange(origin + 1)
    same = history[data.dow[history] == data.dow[t]]
    step = data.last_step(origin)[t]
    baseline = np.maximum(otb[0] + (data.otb[same, :, -1] - data.otb[same, :, step]).mean(0), 0)

    leads = data.max_lead - np.arange(data.n_steps)
    stage_data = {
        "final_rooms": float(actual.sum()), "capacity": float(data.capacity[t]),
        "on_books_at_origin": float(otb.sum()), "pickup_to_come": float(actual.sum() - otb.sum()),
        "future_arrivals": float(true_arr.sum()), "future_cancels": float(true_can.sum()),
        "censored_snapshots": int(data.sold_out[t].any(axis=0).sum()),
        "zero_share": round(float((data.arrivals[t] == 0).mean()), 3),
        "flags": {"citywide_event": bool(data.event[t]), "renovation": bool(data.renovation[t]),
                  "competitor": bool(data.competitor[t])},
        "lead_times": leads.tolist(),
        "curves": {name: _r(data.otb[t, i]) for i, name in enumerate(SEGMENTS)},
    }

    def per_segment(name: str) -> list[dict[str, Any]]:
        q = np.percentile(rooms[name], [10, 50, 90], axis=0)
        return [{"segment": s, "on_books": float(otb[0, i]), "p10": round(float(q[0, i]), 1),
                 "p50": round(float(q[1, i]), 1), "p90": round(float(q[2, i]), 1),
                 "actual": float(actual[i])} for i, s in enumerate(SEGMENTS)]

    stage_kalman = {**_score(rooms["kalman"], actual), "segments": per_segment("kalman")}
    stage_bayes = {
        **_score(rooms["bayes"], actual), "segments": per_segment("bayes"),
        "event_multiplier": round(float(np.exp(posterior.samples["beta_event"]).mean()), 3),
        "renovation_multiplier": round(float(np.exp(posterior.samples["beta_ren"]).mean()), 3),
    }
    stage_blend = {
        **_score(rooms["blend"], actual), "segments": per_segment("blend"),
        "mean_kalman_weight": round(float((weight * (future @ buckets.matrix)).sum() / future.sum()), 3),
        "baseline_property": round(float(baseline.sum()), 1),
        "baseline_segment_wape": round(wape(actual, baseline), 4),
    }

    blend = rooms["blend"]
    total = aggregate_property(blend)
    seg_p50, seg_p90 = np.percentile(blend, [50, 90], axis=0)
    stage_reconcile = {
        "property_mean": round(float(total.mean()), 2),
        "sum_of_segment_means": round(float(blend.mean(0).sum()), 2),
        "coherence_gap": round(float(abs(total.mean() - blend.mean(0).sum())), 6),
        "property_p50": round(float(np.percentile(total, 50)), 1),
        "sum_of_segment_p50": round(float(seg_p50.sum()), 1),
        "property_p90": round(float(np.percentile(total, 90)), 1),
        "sum_of_segment_p90": round(float(seg_p90.sum()), 1),
    }

    revenue = aggregate_property(outs["blend"]["revenue"][:, 0])
    true_revenue = float(truth["revenue"].sum())
    q_rev = quantile_summary(revenue)
    stage_revenue = {
        "actual": round(true_revenue, 0),
        **{k: round(float(q_rev[k]), 0) for k in ("p10", "p50", "p90")},
        "error_pct": round(float((q_rev["p50"] - true_revenue) / true_revenue), 4),
        "expected_adr": round(float((revenue / np.maximum(total, 1e-9)).mean()), 2),
        "actual_adr": round(true_revenue / float(truth["rooms"].sum()), 2),
        "crps": round(crps_ensemble(revenue[:, None], np.array([true_revenue])), 0),
        "segments": [{"segment": s, "p50": round(float(np.median(outs["blend"]["revenue"][:, 0, i])), 0),
                      "actual": round(float(truth["revenue"][i]), 0)}
                     for i, s in enumerate(SEGMENTS)],
    }

    cap = float(data.capacity[t])
    costs = settings["overbooking"]
    over = overbook(total, aggregate_property(outs["blend"]["gross"][:, 0]), cap, costs["walk_cost"],
                    costs["spoil_cost"], np.random.default_rng(11))
    displaced = np.maximum(total + GROUP_SIZE - cap, 0) - np.maximum(total - cap, 0)
    stage_overbooking = {
        **{k: over[k] for k in ("recommended_buffer", "optimal_buffer_if_demand", "walk_probability",
                                "prob_demand_exceeds_capacity", "expected_show_rate")},
        "actual_show_rate": round(float(truth["rooms"].sum() / max(truth["gross"].sum(), 1e-9)), 4),
        "actual_over_capacity": bool(actual.sum() > cap),
        "group_size": GROUP_SIZE,
        "rooms_displaced": round(float(displaced.mean()), 2),
    }

    # Apply the next day's real snapshot to the filter and compare its expected finals.
    S, M = data.n_dates, len(SEGMENTS)
    lead = np.arange(S) - (origin + 1)
    is_open = np.where((lead >= 0) & (lead <= data.max_lead))[0]
    night_arr, night_can = np.zeros((S, M)), np.zeros((S, M))
    night_arr[is_open] = data.arrivals[is_open, :, data.max_lead - lead[is_open]]
    night_can[is_open] = data.cancels[is_open, :, data.max_lead - lead[is_open]]
    updated = kf.nightly_update(kalman, data, origin + 1, night_arr, night_can, np.ones((S, M), bool))
    before = otb[0] + kf.expected_remaining(kalman, data, rows)[0][0]
    after = data.otb_at_asof(origin + 1)[t] + kf.expected_remaining(updated, data, rows)[0][0]
    stage_nightly = {
        "snapshot_date": str(data.dates[origin + 1]),
        "rooms_booked_that_day": float((night_arr[t] - night_can[t]).sum()),
        "before": round(float(before.sum()), 1), "after": round(float(after.sum()), 1),
        "error_before": round(float(abs(before.sum() - actual.sum())), 1),
        "error_after": round(float(abs(after.sum() - actual.sum())), 1),
        "segments": [{"segment": s, "before": round(float(before[i]), 1),
                      "after": round(float(after[i]), 1), "actual": float(actual[i])}
                     for i, s in enumerate(SEGMENTS)],
    }

    scenario = {}
    for name, flag in (("without_event", 0.0), ("with_event", 1.0)):
        a, c, rate = predict(posterior, data, buckets, rows, asof_index=origin,
                             flags={"event": np.array([flag])}, seed=7)
        out = finalise(otb, otb_adr, a, c, rate)
        scenario[name] = {
            "rooms_p50": round(float(np.median(aggregate_property(out["rooms"][:, 0]))), 1),
            "revenue_p50": round(float(np.median(aggregate_property(out["revenue"][:, 0]))), 0),
            "prob_over_capacity": round(float((aggregate_property(out["rooms"][:, 0]) > cap).mean()), 4),
        }

    return {
        "title": EXAMPLES[key]["title"], "rule": EXAMPLES[key]["rule"], "horizon": horizon,
        "stay_date": str(data.dates[t]), "origin_date": str(data.dates[origin]),
        "data": stage_data, "kalman": stage_kalman, "bayes": stage_bayes, "blend": stage_blend,
        "reconcile": stage_reconcile, "revenue": stage_revenue, "overbooking": stage_overbooking,
        "nightly": stage_nightly, "scenario": scenario,
    }


def build_flow(data: PaceData, settings: dict[str, Any], buckets: Buckets,
               overbook: Overbook) -> dict[str, Any]:
    chosen = select_examples(data)
    return {"examples": {key: trace_example(data, settings, buckets, key, t, overbook)
                         for key, t in chosen.items()}}
