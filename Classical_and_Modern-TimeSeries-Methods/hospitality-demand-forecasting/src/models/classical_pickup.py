"""Vectorized additive and multiplicative (chain-ladder) pickup benchmarks."""
import numpy as np

MAX_FACTOR = 25.0


def additive_pickup(otb_now, comp_curve, t):
    """Y(t') = B(t) + mean(comp(t') - comp(t)). Returns [n, L]."""
    comp_now = comp_curve[np.arange(len(t)), t]
    return otb_now[:, None] + comp_curve - comp_now[:, None]


def multiplicative_pickup(otb_now, comp_curve, t):
    """Y(t') = B(t) * sum(comp(t')) / sum(comp(t)); falls back to additive when comps are empty."""
    comp_now = comp_curve[np.arange(len(t)), t]
    usable = comp_now >= 0.5
    factor = np.clip(comp_curve / np.where(usable, comp_now, 1.0)[:, None], 0.0, MAX_FACTOR)
    return np.where(usable[:, None], otb_now[:, None] * factor, additive_pickup(otb_now, comp_curve, t))


METHODS = {"additive_pickup": additive_pickup, "mult_pickup": multiplicative_pickup}


def predict(frame, s, d, t, method: str) -> np.ndarray:
    """Point trajectory [n, L] indexed by lead; leads at or above the cutoff hold observed OTB."""
    s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
    observed = frame.panel.otb[s, d]
    comp = frame.comp_curve(s, d, t)
    otb_now = observed[np.arange(len(t)), t]
    future = np.maximum(METHODS[method](otb_now, comp, t), 0.0)
    leads = np.arange(observed.shape[1])[None, :]
    return np.where(leads < t[:, None], future, observed).astype(np.float32)
