"""Stage-by-stage trace of two out-of-sample examples, plus metrics over all test pairs.

Examples are chosen from demand alone, never from forecast errors.
"""
import numpy as np

from config import settings
from src.features.engineering import FEATURE_NAMES, build_features, open_mask
from src.reconciliation import hierarchy as H
from src.reconciliation.volume_rate import coherence_audit

BOTTOM = slice(H.N_NODES - H.N_BOTTOM, H.N_NODES)
EXAMPLE_RULES = {
    "A": {"title": "Compression date", "horizon": 7,
          "rule": "Sells out after the forecast origin; the one with the most demand."},
    "B": {"title": "Typical date", "horizon": 45,
          "rule": "Does not sell out; the one with median true demand."},
}


def select_examples(panel, o, h) -> dict:
    """Index into the (origin, horizon) test pairs for each example."""
    t = o + h
    demand = panel.demand[t].sum(axis=(1, 2))
    sellout = panel.sellout_lead[t]
    chosen = {}
    at_a = h == EXAMPLE_RULES["A"]["horizon"]
    pool = np.nonzero(at_a & (sellout >= 0) & (sellout < h))[0]
    if pool.size == 0:   # no late sell-out in the window: take the busiest date at this horizon
        pool = np.nonzero(at_a)[0]
    chosen["A"] = int(pool[np.argmax(demand[pool])])
    at_b = h == EXAMPLE_RULES["B"]["horizon"]
    pool = np.nonzero(at_b & (sellout < 0))[0]
    if pool.size == 0:
        pool = np.nonzero(at_b)[0]
    chosen["B"] = int(pool[np.argsort(demand[pool])[len(pool) // 2]])
    return chosen


def _wape(actual, forecast) -> float:
    return float(np.abs(forecast - actual).sum() / max(np.abs(actual).sum(), 1e-9) * 100)


def _buckets(by_lead) -> np.ndarray:
    """[4 segments, L] -> [16] bottom-node totals."""
    return np.stack([by_lead[:, lo:hi + 1].sum(-1) for lo, hi in settings.BUCKET_BOUNDS], axis=-1).ravel()


def _example(key, i, store, restated, o, h, candidates, outputs, true_rn, true_rev) -> dict:
    panel = store.panel
    origin, horizon = int(o[i]), int(h[i])
    t = origin + horizon
    capacity = panel.capacity
    mask = open_mask(np.array([horizon]))[0]
    features = build_features(store, np.array([origin]), np.array([horizon]))[0]
    truth, truth_rev = true_rn[t], true_rev[t]

    booked, demand = _buckets(panel.booked[t]), _buckets(panel.demand[t])
    em = _buckets(restated.booked[t])
    leads = list(range(0, 91))   # booking curve: rooms on the books by days before arrival
    curve = {name: [float(cube[t].sum(axis=0)[lead:].sum()) for lead in leads]
             for name, cube in (("booked", panel.booked), ("true_demand", panel.demand))}
    stage_data = {
        "sellout_lead": int(panel.sellout_lead[t]), "capacity": capacity, "booked": float(booked.sum()),
        "true_demand": float(demand.sum()), "turned_away": float(demand.sum() - booked.sum()),
        "on_books_at_origin": float(store.obs[t, 0, horizon]),
        "pickup_still_to_come": float(truth[0] - store.obs[t, 0, horizon]),
        "leads": leads, "curve": curve,
    }
    stage_unconstraining = {
        "censored_cells": int((np.abs(booked - demand) > 1e-9).sum()),
        "constrained_total": float(booked.sum()), "em_total": float(em.sum()),
        "true_total": float(demand.sum()),
        "constrained_mae": float(np.abs(booked - demand).mean()),
        "em_mae": float(np.abs(em - demand).mean()),
        "cells": [{"node": n, "booked": float(booked[j]), "em": float(em[j]), "true": float(demand[j])}
                  for j, n in enumerate(H.BOTTOM_NAMES)],
    }

    column = {name: features[:, j] for j, name in enumerate(FEATURE_NAMES)}
    baseline = candidates["additive_pickup_baseline"][i]
    stage_features = {
        "open_bottom_cells": int(mask[BOTTOM].sum()),
        "capacity_pressure": float(column["capacity_pressure"][0]),
        "pace_ratio": float(column["pace_ratio"][0]),
        "baseline_wape": _wape(truth[mask], baseline[mask]),
        "nodes": [{"node": n, "otb": float(column["otb"][j]), "usual_otb": float(column["exp_otb"][j]),
                   "pace_ratio": float(column["pace_ratio"][j]),
                   "usual_pickup": float(column["exp_pickup"][j]),
                   "last_year_final": float(column["last_year_final"][j])}
                  for j, n in enumerate(H.NODE_NAMES[:5])],
    }

    models = [{"model": name, "property_forecast": float(pred[i, 0]),
               "property_error_pct": float((pred[i, 0] - truth[0]) / truth[0] * 100),
               "open_wape": _wape(truth[mask], pred[i][mask])} for name, pred in candidates.items()]

    methods, finals = [], {}
    for method, (rn, rev, adr) in outputs.items():
        rn, rev, adr = rn[:, i], rev[:, i], adr[:, i]
        audit = coherence_audit(rn[:, None], rev[:, None], adr[:, None])
        finals[method] = (rn, rev, adr)
        occupancy = float(min(rn[0], capacity) / capacity)
        methods.append({
            "method": method, "property_rn": float(rn[0]), "sum_of_bottom": float(rn[BOTTOM].sum()),
            "coherence_gap": float(abs(rn[0] - rn[BOTTOM].sum())), "wape": _wape(truth, rn),
            "property_revenue": float(rev[0]), "revenue_wape": _wape(truth_rev, rev),
            "property_adr": float(adr[0]), "revenue_identity_error": audit["revenue_identity"],
            "revenue_aggregation_error": audit["revenue_all_nodes"], "coherent": audit["coherent"],
            "occupancy": occupancy, "staffing_level": settings.staffing_level(occupancy)[0],
        })

    nodes = [{"node": n, "on_books": float(store.obs[t, j, horizon]), "true": float(truth[j]),
              "true_revenue": float(truth_rev[j]),
              **{f"{m}_rn": float(v[0][j]) for m, v in finals.items()},
              "mint_adr": float(finals["mint"][2][j]), "mint_revenue": float(finals["mint"][1][j])}
             for j, n in enumerate(H.NODE_NAMES)]

    true_occupancy = float(min(truth[0], capacity) / capacity)
    return {
        "key": key, **EXAMPLE_RULES[key], "origin": str(panel.dates[origin]),
        "stay_date": str(panel.dates[t]), "horizon": horizon,
        "data": stage_data, "unconstraining": stage_unconstraining, "features": stage_features,
        "models": models, "methods": methods, "nodes": nodes,
        "actual": {"property_rn": float(truth[0]), "property_revenue": float(truth_rev[0]),
                   "property_adr": float(truth_rev[0] / truth[0]), "occupancy": true_occupancy,
                   "staffing_level": settings.staffing_level(true_occupancy)[0]},
    }


def _operations(outputs, truth_property, capacity) -> list:
    """Occupancy and staffing-level accuracy over every test pair."""
    def levels(occupancy):
        return np.array([settings.staffing_level(v)[0] for v in occupancy])

    actual = np.minimum(truth_property, capacity) / capacity
    actual_levels = levels(actual)
    rows = []
    for method, (rn, _, _) in outputs.items():
        occupancy = np.minimum(rn[0], capacity) / capacity
        rows.append({"method": method,
                     "occupancy_mae_points": float(np.abs(occupancy - actual).mean() * 100),
                     "staffing_level_hit_rate": float((levels(occupancy) == actual_levels).mean() * 100)})
    return rows


def build_flow(store, restated, o, h, candidates, outputs, true_rn, true_rev) -> dict:
    """candidates: {model: [P, 21]} final room nights; outputs: {method: (rn, rev, adr) [21, P]}."""
    t = o + h
    actual_adr = true_rev[t, 0] / true_rn[t, 0]
    return {
        "examples": [_example(k, i, store, restated, o, h, candidates, outputs, true_rn, true_rev)
                     for k, i in select_examples(store.panel, o, h).items()],
        "overall": {
            "test_pairs": int(len(o)), "test_origins": int(len(np.unique(o))),
            "first_stay_date": str(store.panel.dates[t.min()]),
            "last_stay_date": str(store.panel.dates[t.max()]),
            "adr_mape": {m: float(np.mean(np.abs(v[2][0] - actual_adr) / actual_adr) * 100)
                         for m, v in outputs.items()},
            "operations": _operations(outputs, true_rn[t, 0], store.panel.capacity),
        },
    }
