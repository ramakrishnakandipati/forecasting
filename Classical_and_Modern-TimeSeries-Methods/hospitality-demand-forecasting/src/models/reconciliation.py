"""Segment -> Property -> Portfolio reconciliation (Bottom-Up and MinT) with torch solvers."""
import numpy as np
import torch

from src.utils.gpu_utils import get_device


def summing_matrix(n_props: int, n_segs: int) -> np.ndarray:
    """Rows: portfolio, then properties, then bottom (property x segment) series."""
    n_bottom = n_props * n_segs
    portfolio = np.ones((1, n_bottom))
    properties = np.kron(np.eye(n_props), np.ones((1, n_segs)))
    return np.vstack([portfolio, properties, np.eye(n_bottom)])


def shrinkage_covariance(residuals: np.ndarray) -> np.ndarray:
    """Schafer-Strimmer shrinkage of the residual covariance towards its diagonal. residuals: [N, M]."""
    x = torch.as_tensor(residuals, dtype=torch.float64, device=get_device())
    n = x.shape[0]
    x = x - x.mean(0)
    cov = x.T @ x / (n - 1)
    sd = cov.diag().clamp(min=1e-8).sqrt()
    z = x / sd
    corr = z.T @ z / (n - 1)
    w = z.unsqueeze(2) * z.unsqueeze(1)
    var_corr = n / (n - 1) ** 3 * ((w - w.mean(0)) ** 2).sum(0)
    off = ~torch.eye(len(sd), dtype=torch.bool, device=x.device)
    lam = (var_corr[off].sum() / (corr[off] ** 2).sum().clamp(min=1e-12)).clamp(0, 1)
    shrunk = lam * torch.diag(cov.diag()) + (1 - lam) * cov
    shrunk += torch.eye(len(sd), dtype=torch.float64, device=x.device) * 1e-6
    return shrunk.cpu().numpy()


def mint_reconcile(base: np.ndarray, s_mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    """base: [M, H] all-level forecasts. Returns S (S'W^-1 S)^-1 S'W^-1 y, kept non-negative."""
    device = get_device()
    y = torch.as_tensor(base, dtype=torch.float64, device=device)
    s = torch.as_tensor(s_mat, dtype=torch.float64, device=device)
    w_t = torch.as_tensor(w, dtype=torch.float64, device=device)
    w_inv_s = torch.linalg.solve(w_t, s)
    g = torch.linalg.solve(s.T @ w_inv_s, w_inv_s.T)
    bottom = (g @ y).clamp(min=0)  # rooms cannot be negative; re-aggregate to stay coherent
    return (s @ bottom).cpu().numpy()


def bottom_up(bottom: np.ndarray, s_mat: np.ndarray) -> np.ndarray:
    return s_mat @ bottom
