"""Carry every model through the whole flow on its own and record metrics per stage.

Re-runs the evaluation part of the pipeline (same seed and splits). Each model gets its own
out-of-fold residual covariance, then MinT, volume-rate and the staffing rule.

    python presentation/analyze_models.py      -> presentation/assets/model_comparison.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from config import settings  # noqa: E402
from src.data.simulator import simulate  # noqa: E402
from src.data.unconstraining import unconstrain  # noqa: E402
from src.features.engineering import FEATURE_NAMES, Store, build_features, open_mask  # noqa: E402
from src.models.ensemble import blend_weights, residuals_by_band  # noqa: E402
from src.pipeline import train_predict as tp  # noqa: E402
from src.reconciliation import hierarchy as H  # noqa: E402
from src.reconciliation.mint import shrinkage_covariance  # noqa: E402
from src.utils import gpu_utils  # noqa: E402

NAMES = ["xgboost", "lightgbm", "deep", "ensemble", "additive_pickup", "seasonal_naive"]


def baseline_pickup(store, o, h):
    """Remaining pickup [2, P, 21] of the additive-pickup and seasonal-naive baselines."""
    mask = open_mask(h)
    additive = build_features(store, o, h)[:, :, FEATURE_NAMES.index("exp_pickup")] * mask
    t = o + h
    naive = np.maximum(store.unc[t - 7 * np.ceil(h / 7).astype(int), :, 0] - store.obs[t, :, h], 0) * mask
    return np.stack([additive, naive])


def main():
    gpu_utils.set_seed(settings.SEED)
    device = settings.detect_device()
    devices = {"xgboost": device, "deep": device, "lightgbm": gpu_utils.lightgbm_device(),
               "linear_algebra": device}
    panel = simulate()
    n = panel.n_hist
    test_origins = np.arange(n - settings.TEST_WINDOW, n - settings.TEST_WINDOW // 2,
                             settings.TEST_ORIGIN_STEP)
    test_start = int(test_origins[0])
    restated = unconstrain(panel, fit_end=test_start)
    store = Store.build(panel, restated)

    # Out-of-fold predictions of the three trained models, plus baselines on the same pairs.
    oof_models, oof_actual, oof_h = tp.out_of_fold(store, test_start, devices, False, print)
    oof_base = []
    for offset in settings.FOLD_OFFSETS:
        cut = test_start - offset
        o, h = tp.make_pairs(np.arange(cut, cut + settings.FOLD_LENGTH, 7), test_start, settings.MAX_HORIZON)
        oof_base.append(baseline_pickup(store, o, h))
    mask = open_mask(oof_h)
    weights = blend_weights(oof_models[:, mask].T, oof_actual[mask])
    oof = np.concatenate([oof_models, np.tensordot(weights, oof_models, axes=1)[None],
                          np.concatenate(oof_base, axis=1)])

    ensemble = tp.Ensemble(devices, False).fit(store, test_start)
    o, h = tp.make_pairs(test_origins, n - 1, settings.MAX_HORIZON)
    model_pickup, adr = ensemble.predict(store, o, h)
    test = np.concatenate([model_pickup, np.tensordot(weights, model_pickup, axes=1)[None],
                           baseline_pickup(store, o, h)])
    proportions = tp.topdown_proportions(store, test_start)

    t = o + h
    true_rn = tp._node_totals(panel.demand)[t].T
    true_rev = tp._node_totals(panel.demand_rev)[t].T
    open_cells = open_mask(h).T
    capacity = panel.capacity

    def levels(occupancy):
        return np.array([settings.staffing_level(v)[0] for v in occupancy])

    true_occ = np.minimum(true_rn[0], capacity) / capacity
    rows = []
    for i, name in enumerate(NAMES):
        covariances = [shrinkage_covariance(r)[0] for r in residuals_by_band(oof_h, oof_actual, oof[i])]
        base_rn, _, _ = tp.assemble(store, o, h, test[i], adr, "base", covariances, proportions)
        rn, rev, rate = tp.assemble(store, o, h, test[i], adr, "mint", covariances, proportions)
        occupancy = np.minimum(rn[0], capacity) / capacity
        row = {
            "model": name,
            "open_wape": tp.accuracy(true_rn[open_cells], base_rn[open_cells])["wape"],
            "open_rmse": tp.accuracy(true_rn[open_cells], base_rn[open_cells])["rmse"],
            "open_mape": tp.accuracy(true_rn[open_cells], base_rn[open_cells])["mape"],
            "base_wape": tp.accuracy(true_rn, base_rn)["wape"],
            "mint_wape": tp.accuracy(true_rn, rn)["wape"],
            "mint_rmse": tp.accuracy(true_rn, rn)["rmse"],
            "revenue_wape": tp.accuracy(true_rev, rev)["wape"],
            "occupancy_mae": float(np.abs(occupancy - true_occ).mean() * 100),
            "staffing_hit": float((levels(occupancy) == levels(true_occ)).mean() * 100),
            "coherence_gap_base": float(np.abs(base_rn[0] - base_rn[-H.N_BOTTOM:].sum(0)).mean()),
        }
        for lo, hi in settings.HORIZON_BANDS:
            band = (h >= lo) & (h <= hi)
            cells = open_cells & band[None, :]
            row[f"band_{lo}_{hi}"] = tp.accuracy(true_rn[cells], base_rn[cells])["wape"]
        rows.append(row)
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

    out = HERE / "assets" / "model_comparison.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"weights": dict(zip(NAMES[:3], weights.tolist())), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
