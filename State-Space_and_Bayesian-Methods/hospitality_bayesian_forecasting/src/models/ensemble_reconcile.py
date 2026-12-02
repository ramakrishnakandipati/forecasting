"""Horizon blending of Kalman and Bayesian draws, and bottom-up aggregation."""

from __future__ import annotations

import numpy as np

QUANTILES: tuple[int, ...] = (10, 25, 50, 75, 80, 90)


def kalman_weight(lead_mid: np.ndarray, cutoff: float, width: float) -> np.ndarray:
    """Smooth weight on the Kalman filter: near 1 below the cutoff, near 0 above it."""
    return 1.0 / (1.0 + np.exp((lead_mid - (cutoff + 0.5)) / max(width, 1e-6)))


def blend_draws(kalman: np.ndarray, bayes: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Quantile-average two (draws, ..., bucket) samples cell by cell.

    The blended values keep the rank order of the Bayesian draws, preserving the
    dependence across dates, segments and buckets that aggregation relies on.
    """
    mixed = weight * np.sort(kalman, axis=0) + (1 - weight) * np.sort(bayes, axis=0)
    ranks = np.argsort(np.argsort(bayes, axis=0, kind="stable"), axis=0, kind="stable")
    return np.take_along_axis(mixed, ranks, axis=0)


def quantile_summary(draws: np.ndarray) -> dict[str, np.ndarray]:
    """Quantiles and mean over the draw axis."""
    q = np.percentile(draws, QUANTILES, axis=0)
    out = {f"p{level}": q[i] for i, level in enumerate(QUANTILES)}
    out["mean"] = draws.mean(axis=0)
    return out


def finalise(otb: np.ndarray, otb_adr: np.ndarray, arrivals: np.ndarray, cancels: np.ndarray,
             adr: np.ndarray) -> dict[str, np.ndarray]:
    """Turn (draws, N, M, B) pickup into rooms and revenue at arrival, each (draws, N, M).

    Cancellations are assumed to remove rooms at the blended rate of all bookings.
    """
    gross = otb[None] + arrivals.sum(-1)
    rooms = np.clip(gross - cancels.sum(-1), 0.0, None)
    future_value = (arrivals * adr).sum(-1)
    blended = np.where(gross > 0,
                       (otb[None] * otb_adr[None] + future_value) / np.maximum(gross, 1e-9),
                       adr.mean(-1))
    return {"rooms": rooms, "gross": gross, "adr": blended, "revenue": rooms * blended}


def aggregate_property(draws: np.ndarray) -> np.ndarray:
    """Bottom-up total over segments (last axis), per draw so quantiles stay coherent."""
    return draws.sum(axis=-1)
