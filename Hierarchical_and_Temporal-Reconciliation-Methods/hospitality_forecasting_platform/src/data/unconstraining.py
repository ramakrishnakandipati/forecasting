"""Parametric EM demand unconstraining per (segment, lead bucket, day-of-week).

Each group is Normal(mu, sigma). A censored value x only reveals Y >= x, so the E-step uses
truncated-normal moments built from the inverse Mills ratio phi(a) / (1 - Phi(a)).
"""
from dataclasses import dataclass

import numpy as np
import torch

from config import settings
from src.data.simulator import Panel
from src.utils.gpu_utils import get_device

_SQRT_2 = 2.0 ** 0.5
_SQRT_2PI = (2.0 * np.pi) ** 0.5


def inverse_mills(a: torch.Tensor) -> torch.Tensor:
    """phi(a) / (1 - Phi(a)), stable in both tails via the scaled complementary error function."""
    return (2.0 / _SQRT_2PI) / torch.special.erfcx(a / _SQRT_2)


def em_censored_normal(x, censored, valid, n_iter: int = 200, tol: float = 1e-6, device=None):
    """Batched EM. x, censored, valid: [G, N]. Returns mu[G], sigma[G], iterations used."""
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
        h = inverse_mills((x - m) / s)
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
class Unconstrained:
    booked: np.ndarray       # [n_hist, 4, L]
    revenue: np.ndarray      # [n_hist, 4, L]
    censored: np.ndarray     # [n_hist, 4 buckets]
    iterations: int


def unconstrain(panel: Panel, fit_end: int | None = None, device=None) -> Unconstrained:
    """Restate historical dates. EM parameters are fitted on dates before `fit_end` only.

    A bucket is censored when the house filled at a lead day that reaches into it: only
    bookings that would have arrived at or after the sell-out can have been turned away.
    """
    device = device or get_device()
    n = panel.n_hist
    fit_end = n if fit_end is None else fit_end
    booked, revenue = panel.booked[:n].copy(), panel.revenue[:n].copy()
    sellout = panel.sellout_lead[:n]
    bounds = settings.BUCKET_BOUNDS
    values = np.stack([booked[:, :, lo:hi + 1].sum(-1) for lo, hi in bounds], axis=-1)  # [n, 4, 4]
    censored = np.stack([sellout >= lo for lo, _ in bounds], axis=-1)                   # [n, 4]
    dow = (panel.dates[:n].astype("int64") + 3) % 7

    groups = [np.nonzero(dow[:fit_end] == k)[0] for k in range(7)]
    width = max(len(g) for g in groups)
    keys = [(s, b, k) for s in range(4) for b in range(4) for k in range(7)]
    x = np.zeros((len(keys), width))
    c, v = np.zeros_like(x, dtype=bool), np.zeros_like(x, dtype=bool)
    for row, (s, b, k) in enumerate(keys):
        g = groups[k]
        x[row, :len(g)], c[row, :len(g)], v[row, :len(g)] = values[g, s, b], censored[g, b], True
    mu, sigma, iterations = em_censored_normal(x, c, v, device=device)
    mu, sigma = mu.reshape(4, 4, 7), sigma.reshape(4, 4, 7)

    for b, (lo, hi) in enumerate(bounds):
        dates = np.nonzero(censored[:, b])[0]
        if dates.size == 0:
            continue
        # Typical shape of demand inside the bucket, learned from uncensored training dates.
        clean = np.nonzero(~censored[:fit_end, b])[0]
        shape = panel.booked[clean][:, :, lo:hi + 1].mean(axis=0) + 1e-6      # [4, width]
        obs = values[dates, :, b]
        m, s = mu[:, b, dow[dates]].T, sigma[:, b, dow[dates]].T
        h = inverse_mills(torch.from_numpy((obs - m) / s)).numpy()
        uplift = np.maximum(m + s * h - obs, 0.0)                             # E[Y | Y > x] - x
        reach = np.arange(lo, hi + 1)[None, :] <= sellout[dates][:, None]     # leads at/after sell-out
        weight = shape[None] * reach[:, None, :]
        weight = weight / np.maximum(weight.sum(-1, keepdims=True), 1e-12)
        extra = uplift[:, :, None] * weight
        window = booked[dates, :, lo:hi + 1]
        money = revenue[dates, :, lo:hi + 1]
        rate = money.sum(-1) / np.maximum(window.sum(-1), 1e-9)
        booked[dates, :, lo:hi + 1] = window + extra
        revenue[dates, :, lo:hi + 1] = money + extra * rate[:, :, None]
    return Unconstrained(booked, revenue, censored, iterations)
