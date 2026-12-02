"""Two-stage volume-rate reconciliation: Revenue = Room Nights x ADR at every node."""
import numpy as np

from src.reconciliation.hierarchy import N_BOTTOM, N_SEG, S

MIN_RN = 1e-4


def volume_rate(bottom_rn: np.ndarray, bottom_rev: np.ndarray):
    """bottom_rn, bottom_rev: [16, H]. Returns (rn, rev, adr), each [21, H], float64.

    Bottom nodes with no room nights get zero revenue so the identity stays exact.
    """
    bottom_rn = np.asarray(bottom_rn, dtype=np.float64)
    live = bottom_rn >= MIN_RN
    rn = S @ np.where(live, bottom_rn, 0.0)
    rev = S @ np.where(live, bottom_rev, 0.0)
    adr = rev / np.maximum(rn, MIN_RN)
    return rn, rev, adr


def coherence_audit(rn: np.ndarray, rev: np.ndarray, adr: np.ndarray) -> dict:
    """Largest absolute violations of the aggregation and revenue identities."""
    errors = {
        "top_vs_segments": np.abs(rn[0] - rn[1:1 + N_SEG].sum(0)).max(),
        "top_vs_bottom": np.abs(rn[0] - rn[-N_BOTTOM:].sum(0)).max(),
        "rn_all_nodes": np.abs(rn - S @ rn[-N_BOTTOM:]).max(),
        "revenue_all_nodes": np.abs(rev - S @ rev[-N_BOTTOM:]).max(),
        "revenue_identity": np.abs(rev - rn * adr).max(),
    }
    out = {k: float(v) for k, v in errors.items()}
    out["coherent"] = bool(max(out.values()) < 1e-6)
    return out
