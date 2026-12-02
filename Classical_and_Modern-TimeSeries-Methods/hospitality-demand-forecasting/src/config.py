"""Configuration and repository paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
MODELS_DIR = OUTPUT / "models"
METRICS_DIR = OUTPUT / "metrics"
LOGS_DIR = OUTPUT / "logs"
DATA_DIR = OUTPUT / "data"
SCREENSHOTS_DIR = OUTPUT / "screenshots"
QUANTILES = (0.1, 0.5, 0.9)
VERSION = "1.0.0"


def load_config(quick: bool = False) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    if quick:
        q = cfg["quick"]
        cfg["deep"]["epochs"] = q["epochs"]
        cfg["xgboost"]["n_estimators"] = q["n_estimators"]
        cfg["xgboost"]["leads_per_sample"] = q["leads_per_sample"]
        cfg["backtest"]["n_folds"] = q["n_folds"]
    return cfg


def ensure_dirs() -> None:
    for d in (MODELS_DIR, METRICS_DIR, LOGS_DIR, DATA_DIR, SCREENSHOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
