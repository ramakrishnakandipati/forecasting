"""Central configuration. Imports no torch at module level so the UI stays lightweight."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.environ.get("HFP_ARTIFACTS", ROOT / "artifacts"))
SCREENSHOT_DIR = ROOT / "outputs" / "screenshots"

SEGMENTS = ["Transient", "Corporate", "Group", "OTA"]
BUCKETS = ["0-7d", "8-30d", "31-90d", "90d+"]
BUCKET_BOUNDS = [(0, 7), (8, 30), (31, 90), (91, 180)]  # inclusive lead days
MAX_LEAD = 180

# Horizons in one band share the same set of open lead buckets (open when horizon > lower bound).
HORIZON_BANDS = [(1, 8), (9, 31), (32, 91), (92, 120)]
MAX_HORIZON = 120

CAPACITY = 250
N_DAYS = 1460
MIN_DAYS, MAX_DAYS = 1200, 3650
HISTORY_END = "2026-11-30"
SEED = 42

# Evaluation layout, in days counted back from the end of history.
TEST_WINDOW = 240              # test origins lie in [end-240, end-120]
TEST_ORIGIN_STEP = 10
FOLD_OFFSETS = [360, 270, 180]  # rolling-origin folds, days before the first test origin
FOLD_LENGTH = 90
TRAIN_ORIGIN_STEP = 3
FIRST_ORIGIN = 372             # features need a 52-week lag

XGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=20, reg_lambda=2.0)
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=63, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, min_child_samples=100, reg_lambda=2.0)
TWEEDIE_POWER = 1.3
DEEP_PARAMS = dict(width=128, blocks=3, dropout=0.1, epochs=12, batch_size=4096, lr=2e-3,
                   weight_decay=1e-4)

# Assumption, not learned: own demand changes by this fraction per unit competitor rate change.
COMPETITOR_ELASTICITY = 0.8

# Operations staffing thresholds: (minimum occupancy, level, guidance).
STAFFING_LEVELS = [
    (0.90, "Peak", "Full housekeeping roster plus on-call; add an F&B breakfast shift"),
    (0.75, "High", "Standard roster plus one extra housekeeping shift"),
    (0.55, "Normal", "Standard roster"),
    (0.00, "Low", "Reduced roster; schedule deep cleaning and maintenance"),
]

API_HOST = os.environ.get("HFP_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("HFP_API_PORT", "5000"))
API_URL = os.environ.get("HFP_API_URL", f"http://{API_HOST}:{API_PORT}")
UI_PORT = int(os.environ.get("HFP_UI_PORT", "8501"))


def staffing_level(occupancy: float):
    """(level, guidance) for an occupancy fraction."""
    return next((level, advice) for floor, level, advice in STAFFING_LEVELS if occupancy >= floor)


def detect_device(use_gpu: bool = True) -> str:
    """'cuda' when requested and available, else 'cpu'."""
    import torch
    return "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
