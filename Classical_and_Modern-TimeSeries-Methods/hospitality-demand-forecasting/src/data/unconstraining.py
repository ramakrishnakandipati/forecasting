"""Expectation-Maximization detruncation of right-censored room demand.

Demand per (property, segment, day-of-week) is modelled as Normal(mu, sigma).
A sold-out date only reveals Y >= x, so the E-step replaces it with the
truncated-normal moments and the M-step re-estimates mu and sigma.
"""
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.gpu_utils import get_device

_SQRT_2 = 2.0 ** 0.5
_SQRT_2PI = (2.0 * np.pi) ** 0.5


def _hazard(a: torch.Tensor) -> torch.Tensor:
    """phi(a) / (1 - Phi(a)), stable in both tails via the scaled complementary error function."""
    return (2.0 / _SQRT_2PI) / torch.special.erfcx(a / _SQRT_2)


def em_censored_normal(x, censored, valid, n_iter: int = 200, tol: float = 1e-6, device=None):
    """Batched EM over groups. x, censored, valid: [G, N]. Returns mu[G], sigma[G], iterations."""
    device = device or get_device()
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)
    v = torch.as_tensor(np.asarray(valid), dtype=torch.bool, device=device)
    c = torch.as_tensor(np.asarray(censored), dtype=torch.bool, device=device) & v
    n = v.sum(1).clamp(min=1).double()
    mu = (x * v).sum(1) / n
    sigma = (((x - mu[:, None]) ** 2 * v).sum(1) / n).sqrt().clamp(min=1.0)
    it = 0
    for it in range(1, n_iter + 1):
        m, s = mu[:, None], sigma[:, None]
        h = _hazard((x - m) / s)
        e1 = m + s * h
        e2 = m ** 2 + s ** 2 + s * (x + m) * h
        y1 = torch.where(c, e1, x)
        y2 = torch.where(c, e2, x ** 2)
        mu_new = (y1 * v).sum(1) / n
        sigma_new = ((y2 * v).sum(1) / n - mu_new ** 2).clamp(min=1.0).sqrt()
        delta = torch.max((mu_new - mu).abs().max(), (sigma_new - sigma).abs().max()).item()
        mu, sigma = mu_new, sigma_new
        if delta < tol:
            break
    return mu.cpu().numpy(), sigma.cpu().numpy(), it


@dataclass
class EMModel:
    mu: np.ndarray        # [S, 7]
    sigma: np.ndarray     # [S, 7]
    fraction: np.ndarray  # [S, L] mean booking fraction on uncensored training dates
    iterations: int

    @classmethod
    def fit(cls, panel, train_idx: np.ndarray) -> "EMModel":
        n_s = panel.n_series
        dow = (panel.dates.astype("int64") + 3) % 7
        groups = [train_idx[dow[train_idx] == k] for k in range(7)]
        width = max(len(g) for g in groups)
        x = np.zeros((n_s * 7, width))
        c = np.zeros_like(x, dtype=bool)
        v = np.zeros_like(x, dtype=bool)
        for s in range(n_s):
            for k, g in enumerate(groups):
                row = s * 7 + k
                x[row, : len(g)] = panel.otb[s, g, 0]
                c[row, : len(g)] = panel.censored[s, g]
                v[row, : len(g)] = True
        mu, sigma, it = em_censored_normal(x, c, v)
        fraction = np.zeros((n_s, panel.otb.shape[2]), dtype=np.float32)
        for s in range(n_s):
            clean = train_idx[~panel.censored[s, train_idx]]
            total = panel.otb[s, clean].sum(axis=0)
            fraction[s] = total / max(total[0], 1.0)
        return cls(mu.reshape(n_s, 7), sigma.reshape(n_s, 7), fraction, it)

    def unconstrain(self, panel) -> np.ndarray:
        """Return otb curves [S, D, L] with censored dates detruncated."""
        out = panel.otb.copy()
        dow = (panel.dates.astype("int64") + 3) % 7
        s_idx, d_idx = np.nonzero(panel.censored)
        if s_idx.size == 0:
            return out
        x = panel.otb[s_idx, d_idx, 0].astype(np.float64)
        mu, sigma = self.mu[s_idx, dow[d_idx]], self.sigma[s_idx, dow[d_idx]]
        h = _hazard(torch.from_numpy((x - mu) / sigma)).numpy()
        final = np.maximum(mu + sigma * h, x)  # E[Y | Y > x]
        t_full = panel.full_lead[panel.prop_of(s_idx), d_idx]
        for s, d, tf, base, y in zip(s_idx, d_idx, t_full, x, final):
            if tf <= 0:
                out[s, d, 0] = y
                continue
            f = self.fraction[s, : tf + 1]
            progress = np.clip((f - f[tf]) / max(1.0 - f[tf], 1e-3), 0.0, 1.0)
            out[s, d, : tf + 1] = base + (y - base) * progress
        return out
