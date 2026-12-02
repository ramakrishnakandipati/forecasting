"""Leakage-safe (stay_date, lead_time) pace features.

Every value for a sample (series s, stay date d, cutoff lead t) uses only
snapshots at lead >= t for date d, and comparable dates already completed on the
forecast date d - t.
"""
from dataclasses import dataclass

import numpy as np

N_COMPS = 8


def first_comp_week(d, t, n_history: int) -> np.ndarray:
    """Smallest k such that d - 7k had completed before d - t and exists in history."""
    k_asof = np.asarray(t) // 7 + 1
    k_hist = np.ceil((np.asarray(d) - (n_history - 1)) / 7).astype(int)
    return np.maximum(k_asof, k_hist)


def comp_dates(d, t, n_history: int) -> np.ndarray:
    """[n, N_COMPS] indices of 8 weekday-aligned comparable stay dates."""
    d, t = np.asarray(d), np.asarray(t)
    k0 = first_comp_week(d, t, n_history)
    idx = d[:, None] - 7 * (k0[:, None] + np.arange(N_COMPS)[None, :])
    return np.where(idx >= 0, idx, idx % 7)  # very early dates reuse the first week


@dataclass
class Frame:
    """Panel plus the (EM-unconstrained) history that comparables are drawn from."""
    panel: object
    otb_star: np.ndarray   # [S, D, L]
    n_history: int         # dates >= n_history are not completed (future rows)

    def comp_curve(self, s, d, t, chunk: int = 20000) -> np.ndarray:
        """Mean comparable booking curve [n, L] as of the forecast date."""
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        out = np.empty((len(s), self.otb_star.shape[2]), dtype=np.float32)
        for a in range(0, len(s), chunk):
            idx = comp_dates(d[a:a + chunk], t[a:a + chunk], self.n_history)
            out[a:a + chunk] = self.otb_star[s[a:a + chunk, None], idx].mean(axis=1)
        return out


FEATURE_NAMES = [
    "lead_time", "target_lead", "otb_rooms", "pickup_7d", "pickup_14d", "pace_vs_ly", "published_bar",
    "bar_vs_comp", "event_flag", "dow", "doy_sin", "doy_cos", "property_code", "segment_code",
    "capacity", "otb_adr", "property_otb_occ", "comp_otb_at_lead", "comp_pickup_to_target", "ly_final",
]


def build_features(frame: Frame, s, d, t, target_lead) -> np.ndarray:
    panel = frame.panel
    s, d, t, target_lead = (np.asarray(a, dtype=int) for a in (s, d, t, target_lead))
    p = panel.prop_of(s)
    max_lead = panel.otb.shape[2] - 1
    otb = panel.otb[s, d, t]
    pick7 = otb - panel.otb[s, d, np.minimum(t + 7, max_lead)]
    pick14 = otb - panel.otb[s, d, np.minimum(t + 14, max_lead)]
    ly = d - 364
    has_ly = (ly >= 0) & (ly < frame.n_history)
    ly_safe = np.where(has_ly, ly, 0)
    pace_ly = np.where(has_ly, otb - panel.otb[s, ly_safe, t], np.nan)
    ly_final = np.where(has_ly, frame.otb_star[s, ly_safe, 0], np.nan)
    comps = comp_dates(d, t, frame.n_history)
    comp_t = frame.otb_star[s[:, None], comps, t[:, None]].mean(axis=1)
    comp_target = frame.otb_star[s[:, None], comps, target_lead[:, None]].mean(axis=1)
    comp_bar = panel.bar[p[:, None], comps, t[:, None]].mean(axis=1)
    bar = panel.bar[p, d, t]
    dates = panel.dates[d]
    dow = (dates.astype("int64") + 3) % 7
    angle = 2 * np.pi * (dates - dates.astype("datetime64[Y]")).astype(int) / 365.25
    n_seg = len(panel.segments)
    prop_otb = sum(panel.otb[p * n_seg + k, d, t] for k in range(n_seg))
    adr = np.divide(panel.revenue[s, d, t], otb, out=np.zeros_like(otb), where=otb > 0)
    cols = [t, target_lead, otb, pick7, pick14, pace_ly, bar, bar / comp_bar, panel.event[p, d], dow,
            np.sin(angle), np.cos(angle), p, panel.seg_of(s), panel.capacity[p], adr,
            prop_otb / panel.capacity[p], comp_t, comp_target - comp_t, ly_final]
    return np.column_stack(cols).astype(np.float32)
