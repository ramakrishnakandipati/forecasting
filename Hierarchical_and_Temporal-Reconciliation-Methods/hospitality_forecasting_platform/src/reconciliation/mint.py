"""MinT shrinkage, Bottom-Up and Top-Down reconciliation. Linear algebra runs in torch float64."""
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from config import settings
from src.reconciliation import hierarchy as H
from src.utils.gpu_utils import get_device, to_tensor

METHODS = ("mint", "bottom_up", "top_down")


def shrinkage_covariance(residuals: np.ndarray):
    """Ledoit-Wolf shrinkage on standardised residuals [N, M], rescaled to covariance units.

    Shrinking raw residuals towards a scaled identity would distort nodes of very different size.
    Returns (W, shrinkage intensity).
    """
    sd = np.maximum(residuals.std(axis=0), 1e-3)
    lw = LedoitWolf().fit(residuals / sd)
    w = lw.covariance_ * np.outer(sd, sd)
    return (w + w.T) / 2 + np.eye(len(sd)) * 1e-8, float(lw.shrinkage_)


def mint_projection(s_mat: np.ndarray, w: np.ndarray, device=None) -> np.ndarray:
    """G = (S' W^-1 S)^-1 S' W^-1, shape [n_bottom, m]."""
    device = device or get_device()
    s, w_t = to_tensor(s_mat, device), to_tensor(w, device)
    w_inv_s = torch.linalg.solve(w_t, s)
    return torch.linalg.solve(s.T @ w_inv_s, w_inv_s.T).cpu().numpy()


def mint(base: np.ndarray, s_mat: np.ndarray, w: np.ndarray, device=None) -> np.ndarray:
    """base [m, H] -> coherent [m, H]. Negative bottom values are clipped, then re-aggregated."""
    bottom = mint_projection(s_mat, w, device) @ base
    return s_mat @ np.maximum(bottom, 0.0)


def bottom_up(base: np.ndarray, s_mat: np.ndarray) -> np.ndarray:
    return s_mat @ np.maximum(base[-s_mat.shape[1]:], 0.0)


def top_down(base: np.ndarray, s_mat: np.ndarray, proportions: np.ndarray) -> np.ndarray:
    """Split the top forecast with historical bottom shares (renormalised to sum to one)."""
    p = np.maximum(proportions, 0.0)
    p = p / p.sum()
    return s_mat @ (p[:, None] * np.maximum(base[0:1], 0.0))


def reconcile(base, s_mat, method: str, w=None, proportions=None, device=None) -> np.ndarray:
    if method == "mint":
        return mint(base, s_mat, w, device)
    if method == "bottom_up":
        return bottom_up(base, s_mat)
    if method == "top_down":
        return top_down(base, s_mat, proportions)
    raise ValueError(f"unknown method '{method}', expected one of {METHODS}")


def reconcile_pickup(base: np.ndarray, horizons: np.ndarray, method: str, covariances: list,
                     proportions: list, device=None) -> np.ndarray:
    """Reconcile remaining pickup [P, 21] band by band, over the still-open nodes only.

    Closed buckets are already on the books, so their pickup is fixed at zero.
    """
    out = np.zeros_like(base, dtype=np.float64)
    for band, (lo, hi) in enumerate(settings.HORIZON_BANDS):
        mask = (horizons >= lo) & (horizons <= hi)
        if not mask.any():
            continue
        rows, cols, s_red = H.open_structure(lo)
        y = np.asarray(base, dtype=np.float64)[np.ix_(mask, rows)].T
        out[np.ix_(mask, rows)] = reconcile(y, s_red, method, w=covariances[band],
                                            proportions=proportions[band], device=device).T
    return out
