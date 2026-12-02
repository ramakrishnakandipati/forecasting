"""Hierarchy Property -> Segment -> Segment x Lead-time bucket and its summing matrix S (21 x 16)."""
import numpy as np

from config import settings

N_SEG, N_BKT = len(settings.SEGMENTS), len(settings.BUCKETS)
N_BOTTOM = N_SEG * N_BKT
BOTTOM_NAMES = [f"{s}|{b}" for s in settings.SEGMENTS for b in settings.BUCKETS]
NODE_NAMES = ["Total_Property", *settings.SEGMENTS, *BOTTOM_NAMES]
N_NODES = len(NODE_NAMES)
NODE_LEVEL = np.array([0] + [1] * N_SEG + [2] * N_BOTTOM)
LEVEL_NAMES = {0: "Property", 1: "Segment", 2: "Segment x Lead-Time"}
NODE_SEGMENT = np.array([-1] + list(range(N_SEG)) + [i // N_BKT for i in range(N_BOTTOM)])
NODE_BUCKET = np.array([-1] * (1 + N_SEG) + [i % N_BKT for i in range(N_BOTTOM)])


def summing_matrix() -> np.ndarray:
    total = np.ones((1, N_BOTTOM))
    segments = np.kron(np.eye(N_SEG), np.ones((1, N_BKT)))
    return np.vstack([total, segments, np.eye(N_BOTTOM)])


S = summing_matrix()


def open_structure(horizon: int):
    """(node rows, bottom columns, reduced S) still open at this horizon.

    A bucket is open when some of its lead days (< horizon) are still in the future.
    """
    cols = np.array([i for i in range(N_BOTTOM) if settings.BUCKET_BOUNDS[i % N_BKT][0] < horizon])
    rows = np.nonzero(S[:, cols].sum(axis=1))[0]
    return rows, cols, S[np.ix_(rows, cols)]


def band_of(horizon: int) -> int:
    for i, (lo, hi) in enumerate(settings.HORIZON_BANDS):
        if lo <= horizon <= hi:
            return i
    raise ValueError(f"horizon must be in 1..{settings.MAX_HORIZON}, got {horizon}")
