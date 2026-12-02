"""Non-negative blend weights and rolling-origin out-of-fold residual extraction."""
import numpy as np
from scipy.optimize import nnls

from config import settings
from src.reconciliation import hierarchy as H


def blend_weights(predictions: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """predictions [n, k] from k models. Non-negative least squares, normalised to sum to one."""
    w, _ = nnls(predictions, actual)
    if w.sum() <= 0:
        return np.full(predictions.shape[1], 1.0 / predictions.shape[1])
    return w / w.sum()


def residuals_by_band(horizons: np.ndarray, actual: np.ndarray, forecast: np.ndarray) -> list:
    """actual, forecast: [P, 21]. Per horizon band, residuals [n, m] over that band's open nodes."""
    out = []
    for lo, hi in settings.HORIZON_BANDS:
        rows, _, _ = H.open_structure(lo)
        mask = (horizons >= lo) & (horizons <= hi)
        out.append((actual[mask] - forecast[mask])[:, rows])
    return out
