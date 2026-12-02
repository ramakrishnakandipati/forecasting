"""Regenerate the README results section from output/metrics/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.config import METRICS_DIR  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
ORDER = ["additive_pickup", "mult_pickup", "fourier", "nhits", "tft", "xgboost", "lightgbm", "ensemble"]


def md(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def lead_table(frame, column, fmt="{:.3f}", index="model", order=ORDER) -> str:
    grid = frame.pivot_table(index=index, columns="lead_time", values=column)
    leads = sorted(grid.columns, reverse=True)
    return md([index] + [f"t={int(c)}" for c in leads],
              [[name] + [fmt.format(grid.loc[name, c]) for c in leads] for name in order if name in grid.index])


def build() -> str:
    metrics = pd.read_csv(METRICS_DIR / "benchmarks.csv")
    revenue = pd.read_csv(METRICS_DIR / "revenue_metrics.csv")
    recon = pd.read_csv(METRICS_DIR / "reconciliation_metrics.csv")
    run = json.loads((METRICS_DIR / "run_summary.json").read_text(encoding="utf-8"))
    truth = metrics[metrics.target == "unconstrained_truth"]
    overall = truth[truth.scope == "overall"].set_index("model")
    observed = metrics[(metrics.target == "observed") & (metrics.scope == "overall")].set_index("model")
    by_lead = truth[truth.scope == "lead"]
    segment = truth[truth.scope == "segment"].groupby(["model", "market_segment"])["skill_score"].mean().unstack()
    em, device = run["unconstraining"], run["device"]

    parts = [
        f"Run: {device['device_name']}, CUDA {device['cuda_version']}, {device['precision']}, "
        f"PyTorch {device['torch_version']}. {run['folds']} folds × {run['test_days_per_fold']} stay dates. "
        f"Full pipeline {run['runtime_seconds']:.0f} s. LightGBM device: {run['lightgbm_device']}."
        + (" **Quick-mode run: not representative.**" if run["quick_mode"] else ""),
        "### Overall (all lead times)",
        md(["model", "WMAPE", "Bias", "Skill", "Pinball", "P10–P90 coverage", "WMAPE vs observed"],
           [[m, f"{overall.wmape[m]:.3f}", f"{overall.bias_mpe[m]:+.3f}", f"{overall.skill_score[m]:+.3f}",
             f"{overall.pinball[m]:.2f}", f"{overall.coverage_80[m]:.0%}", f"{observed.wmape[m]:.3f}"]
            for m in ORDER]),
        "Scored against true unconstrained demand, except the last column (capacity-censored actuals).",
        "### WMAPE by lead time", lead_table(by_lead, "wmape"),
        "### Pickup Skill Score by lead time", lead_table(by_lead, "skill_score", "{:+.3f}"),
        "### Forecast Bias by lead time", lead_table(by_lead, "bias_mpe", "{:+.3f}"),
        "### Pinball loss by lead time (room nights)", lead_table(by_lead, "pinball", "{:.2f}"),
        "### Pickup Skill Score by market segment (mean over leads)",
        md(["model", *segment.columns], [[m] + [f"{v:+.3f}" for v in segment.loc[m]] for m in ORDER]),
        "### Room revenue WMAPE (against observed revenue)", lead_table(revenue, "revenue_wmape"),
        "### Reconciliation WMAPE (ensemble base)",
    ]
    for level in ("portfolio", "property", "segment"):
        parts += [f"**{level.title()} level**",
                  lead_table(recon[recon.level == level], "wmape", index="method",
                             order=["base", "bottom_up", "mint"])]
    parts += [
        "`base` is the independent Fourier forecast at portfolio and property level, and the ensemble at "
        "segment level.",
        "### EM unconstraining",
        md(["censored series-dates", "sell-out share of property-dates", "WMAPE censored", "WMAPE after EM"],
           [[em["censored_series_dates"], f"{em['sellout_property_dates_share']:.1%}",
             f"{em['wmape_observed_vs_truth']:.1%}", f"{em['wmape_em_vs_truth']:.1%}"]]),
    ]
    return "\n\n".join(parts)


def main() -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(START)
    tail = rest.split(END)[1]
    path.write_text(f"{head}{START}\n\n{build()}\n\n{END}{tail}", encoding="utf-8")
    print("README results updated")


if __name__ == "__main__":
    main()
