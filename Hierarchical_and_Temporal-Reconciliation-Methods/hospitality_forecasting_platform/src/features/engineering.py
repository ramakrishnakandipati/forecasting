"""Features for (forecast origin, horizon, node). Only information known at the origin is used."""
from dataclasses import dataclass

import numpy as np

from config import settings
from src.data.simulator import Panel
from src.data.unconstraining import Unconstrained
from src.reconciliation import hierarchy as H

N_LEAD = settings.MAX_LEAD + 1
RECENT_WEEKS = 8
FEATURE_NAMES = [
    "horizon", "dow", "dow_sin", "dow_cos", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
    "doy_sin3", "doy_cos3", "holiday", "event", "node", "level", "segment", "bucket",
    "otb", "otb_adr", "otb_last_week", "pace_ratio", "exp_otb", "exp_pickup", "recent_pickup",
    "last_year_final", "last_year_pickup", "exp_adr", "capacity_pressure", "otb_mix",
]


def node_cube(by_segment: np.ndarray) -> np.ndarray:
    """[D, 4, L] -> [D, 21, L]; bottom nodes keep only the lead days of their bucket."""
    d = by_segment.shape[0]
    bottom = np.zeros((d, H.N_SEG, H.N_BKT, N_LEAD))
    for b, (lo, hi) in enumerate(settings.BUCKET_BOUNDS):
        bottom[:, :, b, lo:hi + 1] = by_segment[:, :, lo:hi + 1]
    return np.concatenate([by_segment.sum(1, keepdims=True), by_segment,
                           bottom.reshape(d, H.N_BOTTOM, N_LEAD)], axis=1)


def from_lead(cube: np.ndarray) -> np.ndarray:
    """cum[d, n, l] = bookings with lead >= l, i.e. on the books l days before arrival."""
    return np.cumsum(cube[..., ::-1], axis=-1)[..., ::-1].astype(np.float64)


@dataclass
class Store:
    panel: Panel
    obs: np.ndarray        # observed (constrained) on-the-books, all dates [D, 21, L]
    obs_rev: np.ndarray
    unc: np.ndarray        # unconstrained, historical dates only [n_hist, 21, L]
    unc_rev: np.ndarray

    @classmethod
    def build(cls, panel: Panel, restated: Unconstrained) -> "Store":
        return cls(panel, from_lead(node_cube(panel.booked)), from_lead(node_cube(panel.revenue)),
                   from_lead(node_cube(restated.booked)), from_lead(node_cube(restated.revenue)))


def build_features(store: Store, origins: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """Features [P, 21, F] for P (origin, horizon) pairs."""
    o, h = np.asarray(origins), np.asarray(horizons)
    p, n = len(o), H.N_NODES
    t = o + h
    panel = store.panel
    dates = panel.dates[t]
    dow = (dates.astype("int64") + 3) % 7
    doy = (dates - dates.astype("datetime64[Y]")).astype("int64") + 1

    # Latest already-completed date with the same weekday, and the weeks before it.
    latest = t - 7 * np.ceil(h / 7).astype(int)
    recent = latest[:, None] - 7 * np.arange(RECENT_WEEKS)[None, :]
    hist_otb = store.unc[recent, :, h[:, None]]                      # [P, W, 21]
    pickup = store.unc[recent, :, 0] - hist_otb
    exp_otb, exp_pickup = hist_otb.mean(1), pickup.mean(1)
    pickup_rev = store.unc_rev[recent, :, 0] - store.unc_rev[recent, :, h[:, None]]
    exp_adr = pickup_rev.sum(1) / np.maximum(pickup.sum(1), 1e-9)

    otb = store.obs[t, :, h]
    otb_adr = store.obs_rev[t, :, h] / np.maximum(otb, 1e-9)
    year = t - 364

    def date_col(values):
        return np.repeat(np.asarray(values, dtype=np.float64)[:, None], n, axis=1)

    def node_col(values):
        return np.repeat(np.asarray(values, dtype=np.float64)[None, :], p, axis=0)

    angle = 2 * np.pi * doy / 365.25
    columns = [
        date_col(h), date_col(dow),
        date_col(np.sin(2 * np.pi * dow / 7)), date_col(np.cos(2 * np.pi * dow / 7)),
        *[date_col(f(k * angle)) for k in (1, 2, 3) for f in (np.sin, np.cos)],
        date_col(panel.holiday[t]), date_col(panel.event[t]),
        node_col(np.arange(n)), node_col(H.NODE_LEVEL), node_col(H.NODE_SEGMENT), node_col(H.NODE_BUCKET),
        otb, otb_adr, store.obs[t - 7, :, h], otb / (exp_otb + 1.0), exp_otb, exp_pickup,
        pickup[:, :4].mean(1), store.unc[year, :, 0], store.unc[year, :, 0] - store.unc[year, :, h],
        exp_adr, date_col(store.obs[t, 0, h] / panel.capacity), otb / (otb[:, :1] + 1.0),
    ]
    return np.stack(columns, axis=-1).astype(np.float32)


def open_mask(horizons: np.ndarray) -> np.ndarray:
    """[P, 21] True where the node still has lead days ahead of the origin."""
    lows = np.array([0 if b < 0 else settings.BUCKET_BOUNDS[b][0] for b in H.NODE_BUCKET])
    return lows[None, :] < np.asarray(horizons)[:, None]
