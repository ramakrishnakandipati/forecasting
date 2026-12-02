"""Point and probabilistic forecast metrics. Sample arrays are (draws, n)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def mae(actual: ArrayLike, predicted: ArrayLike) -> float:
    return float(np.mean(np.abs(np.asarray(actual, float) - np.asarray(predicted, float))))


def wape(actual: ArrayLike, predicted: ArrayLike) -> float:
    y = np.asarray(actual, float)
    denom = np.abs(y).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y - np.asarray(predicted, float)).sum() / denom)


def pinball_loss(actual: ArrayLike, predicted: ArrayLike, quantile: float) -> float:
    diff = np.asarray(actual, float) - np.asarray(predicted, float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def crps_ensemble(samples: ArrayLike, actual: ArrayLike) -> float:
    """CRPS of the empirical distribution: E|X-y| - 0.5 E|X-X'|, averaged over targets."""
    x = np.sort(np.asarray(samples, float), axis=0)
    y = np.asarray(actual, float)
    n = x.shape[0]
    term1 = np.mean(np.abs(x - y[None]), axis=0)
    weights = (2 * np.arange(1, n + 1) - n - 1).reshape((n,) + (1,) * (x.ndim - 1))
    half_spread = (weights * x).sum(axis=0) / (n * n)
    return float(np.mean(term1 - half_spread))


def interval_coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    y = np.asarray(actual, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def evaluate_samples(samples: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """All headline metrics for a posterior predictive sample matrix."""
    q05, q10, q50, q90, q95 = np.quantile(samples, [0.05, 0.10, 0.50, 0.90, 0.95], axis=0)
    return {
        "crps": crps_ensemble(samples, actual),
        "wape": wape(actual, q50),
        "mae": mae(actual, q50),
        "pinball_p10": pinball_loss(actual, q10, 0.10),
        "pinball_p50": pinball_loss(actual, q50, 0.50),
        "pinball_p90": pinball_loss(actual, q90, 0.90),
        "coverage_80": interval_coverage(actual, q10, q90),
        "coverage_90": interval_coverage(actual, q05, q95),
    }
