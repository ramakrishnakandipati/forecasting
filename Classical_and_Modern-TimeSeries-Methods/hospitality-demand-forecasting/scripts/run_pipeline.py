"""End-to-end: synthetic data, EM unconstraining, GPU training, backtest and artifacts."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.config import DATA_DIR, LOGS_DIR, METRICS_DIR, MODELS_DIR, VERSION, ensure_dirs, load_config  # noqa: E402
from src.data.synthetic_pms import generate_panel  # noqa: E402
from src.evaluation.backtest import run_backtest, unconstraining_report, wmape  # noqa: E402
from src.models.suite import ModelSuite  # noqa: E402
from src.utils.gpu_utils import log_gpu_info, set_seed  # noqa: E402
from src.utils.logger import get_logger, log_event  # noqa: E402

log = get_logger("pipeline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smoke run: 1 fold, few epochs and trees")
    args = parser.parse_args()
    cfg = load_config(args.quick)
    ensure_dirs()
    for name in ("training_metrics.jsonl", "evaluation_audit.jsonl"):
        (LOGS_DIR / name).unlink(missing_ok=True)
    start = time.time()
    set_seed(cfg["seed"])
    device = log_gpu_info()

    log.info("generating synthetic PMS panel")
    panel = generate_panel(cfg)
    panel.save(DATA_DIR / "panel.npz")
    sellout = float((panel.full_lead >= 0).mean())
    occupancy = float((panel.otb[..., 0].reshape(len(panel.properties), len(panel.segments), -1).sum(1)
                       / panel.capacity[:, None]).mean())
    log.info("sell-out share %.1f%%, mean final occupancy %.1f%%", 100 * sellout, 100 * occupancy)

    forecasts, metrics, revenue, recon = run_backtest(panel, cfg)
    forecasts.to_csv(METRICS_DIR / "backtest_forecasts.csv", index=False, float_format="%.3f")
    metrics.to_csv(METRICS_DIR / "benchmarks.csv", index=False, float_format="%.6f")
    revenue.to_csv(METRICS_DIR / "revenue_metrics.csv", index=False, float_format="%.6f")
    recon.to_csv(METRICS_DIR / "reconciliation_metrics.csv", index=False, float_format="%.6f")

    log.info("training production suite")
    n = len(panel.dates)
    val_days, first = cfg["backtest"]["val_days"], cfg["backtest"]["min_history_days"]
    fit_idx, val_idx = np.arange(first, n - val_days), np.arange(n - val_days, n)
    suite = ModelSuite.train(panel, cfg, fit_idx, val_idx, tag="production")
    suite.save(MODELS_DIR)

    em = unconstraining_report(panel, suite.em)
    em.to_csv(METRICS_DIR / "unconstraining.csv", index=False, float_format="%.3f")
    truth = em["true_demand"].to_numpy(float)
    em_summary = {
        "censored_series_dates": int(len(em)), "sellout_property_dates_share": sellout,
        "iterations": suite.em.iterations,
        "wmape_observed_vs_truth": wmape(truth, em["observed_censored"].to_numpy(float)),
        "wmape_em_vs_truth": wmape(truth, em["em_unconstrained"].to_numpy(float)),
    }
    log_event("evaluation_audit.jsonl", "unconstraining", **em_summary)

    weights = {str(lead): dict(zip(("nhits", "tft", "xgboost", "mult_pickup"), map(float, row)))
               for lead, row in zip(suite.eval_leads, suite.weights)}
    summary = {
        "version": VERSION, "quick_mode": args.quick, "device": device,
        "runtime_seconds": round(time.time() - start, 1),
        "data": {"days": n, "first_date": str(panel.dates[0]), "last_date": str(panel.dates[-1]),
                 "series": panel.n_series, "mean_final_occupancy": occupancy,
                 "production_holdout_start": str(panel.dates[val_idx[0]])},
        "folds": cfg["backtest"]["n_folds"], "test_days_per_fold": cfg["backtest"]["test_days"],
        "unconstraining": em_summary, "ensemble_weights": weights, "lightgbm_device": suite.lgbm.device,
    }
    (METRICS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_event("training_metrics.jsonl", "pipeline_complete", runtime_seconds=summary["runtime_seconds"])

    table = metrics[(metrics.scope == "overall") & (metrics.target == "unconstrained_truth")]
    log.info("overall (vs true demand):\n%s",
             table[["model", "wmape", "bias_mpe", "skill_score", "pinball", "coverage_80"]].to_string(index=False))
    log.info("done in %.1fs", time.time() - start)


if __name__ == "__main__":
    main()
