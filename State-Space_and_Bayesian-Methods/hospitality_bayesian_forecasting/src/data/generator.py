"""Synthetic hospitality booking-pace data with structural breaks and sparsity.

Arrays are (stay_date, segment, step). `step` runs forward in booking time:
step 0 is lead `max_lead` and the last step is the arrival day (lead 0).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEGMENTS: tuple[str, ...] = ("Transient_BAR", "OTA", "Corporate", "Group", "Loyalty_Member")

_SHARE = np.array([0.30, 0.28, 0.18, 0.12, 0.12])
_BASE_ADR = np.array([219.0, 189.0, 175.0, 159.0, 199.0])
_HAZARD = np.array([0.003, 0.006, 0.002, 0.001, 0.002])  # daily cancel probability
_DOW = np.array([  # segment x Monday..Sunday
    [0.80, 0.80, 0.85, 1.00, 1.35, 1.45, 0.90],
    [0.80, 0.78, 0.82, 1.00, 1.35, 1.40, 0.95],
    [1.25, 1.45, 1.45, 1.20, 0.60, 0.40, 0.55],
    [0.95, 1.20, 1.25, 1.20, 0.90, 0.80, 0.70],
    [0.85, 0.85, 0.90, 1.00, 1.25, 1.30, 0.90],
])


@dataclass
class PaceData:
    """Dense booking-pace cube plus latent ground truth."""

    dates: np.ndarray  # datetime64[D], (S,)
    asof_index: int
    dow: np.ndarray
    capacity: np.ndarray
    renovation: np.ndarray
    competitor: np.ndarray
    event: np.ndarray
    arrivals: np.ndarray  # (S, M, T)
    cancels: np.ndarray
    otb: np.ndarray  # rooms on books after the step
    adr: np.ndarray
    sold_out: np.ndarray
    mu_arrival: np.ndarray
    mu_cancel: np.ndarray
    unconstrained_arrivals: np.ndarray

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    @property
    def n_steps(self) -> int:
        return self.arrivals.shape[2]

    @property
    def max_lead(self) -> int:
        return self.n_steps - 1

    @property
    def asof_date(self) -> np.datetime64:
        return self.dates[0] + np.timedelta64(self.asof_index, "D")

    def last_step(self, asof_index: int | None = None) -> np.ndarray:
        """Last observed step per stay date; -1 means bookings are not open yet."""
        asof = self.asof_index if asof_index is None else asof_index
        return np.clip(asof - np.arange(self.n_dates) + self.max_lead, -1, self.max_lead)

    def observed_mask(self, asof_index: int | None = None) -> np.ndarray:
        """(S, T) boolean mask of booking snapshots known at the as-of date."""
        return np.arange(self.n_steps)[None, :] <= self.last_step(asof_index)[:, None]

    def otb_at_asof(self, asof_index: int | None = None) -> np.ndarray:
        """(S, M) rooms on books at the as-of date."""
        last = self.last_step(asof_index)
        picked = self.otb[np.arange(self.n_dates), :, np.maximum(last, 0)]
        return np.where(last[:, None] >= 0, picked, 0.0)

    def adr_on_books(self, asof_index: int | None = None) -> np.ndarray:
        """(S, M) average rate of bookings made up to the as-of date."""
        weight = self.arrivals * self.observed_mask(asof_index)[:, None, :]
        rooms = weight.sum(-1)
        value = (weight * self.adr).sum(-1)
        fallback = self.adr.mean(axis=-1)
        return np.where(rooms > 0, value / np.maximum(rooms, 1), fallback)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: np.asarray(getattr(self, f.name)) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> "PaceData":
        with np.load(path, allow_pickle=False) as raw:
            values: dict[str, Any] = {f.name: raw[f.name] for f in fields(cls)}
        values["asof_index"] = int(values["asof_index"])
        return cls(**values)

    def to_frame(self, observed_only: bool = True) -> pd.DataFrame:
        """Long table with one row per (stay_date, segment, lead_time)."""
        s, m, t = np.meshgrid(np.arange(self.n_dates), np.arange(len(SEGMENTS)),
                              np.arange(self.n_steps), indexing="ij")
        keep = self.observed_mask()[s, t] if observed_only else np.ones(s.shape, bool)
        s, m, t = s[keep], m[keep], t[keep]
        lead = self.max_lead - t
        prior = np.concatenate([np.zeros_like(self.otb[:, :, :1]), self.otb[:, :, :-1]], axis=2)
        return pd.DataFrame({
            "stay_date": self.dates[s], "segment": np.array(SEGMENTS)[m], "lead_time": lead,
            "booking_date": self.dates[s] - lead.astype("timedelta64[D]"), "dow": self.dow[s],
            "otb_prior_rooms": prior[s, m, t], "arrivals": self.arrivals[s, m, t],
            "cancels": self.cancels[s, m, t], "otb_rooms": self.otb[s, m, t], "adr": self.adr[s, m, t],
            "renovation_flag": self.renovation[s], "competitor_entry_flag": self.competitor[s],
            "citywide_event_flag": self.event[s], "capacity": self.capacity[s],
            "sold_out_flag": self.sold_out[s, m, t], "latent_mu_arrival": self.mu_arrival[s, m, t],
            "latent_mu_cancel": self.mu_cancel[s, m, t],
            "latent_unconstrained_arrivals": self.unconstrained_arrivals[s, m, t],
        })


def _lead_profiles(max_lead: int) -> np.ndarray:
    """(M, L) share of demand booked at each lead 0..max_lead."""
    lead = np.arange(max_lead + 1, dtype=float)
    profiles = np.stack([
        np.exp(-lead / 20.0), np.exp(-lead / 14.0), np.exp(-lead / 11.0),
        np.exp(-0.5 * ((lead - 55.0) / 20.0) ** 2), np.exp(-lead / 30.0),
    ])
    return profiles / profiles.sum(axis=1, keepdims=True)


def _negbin(rng: np.random.Generator, mu: np.ndarray, alpha: float) -> np.ndarray:
    return rng.poisson(rng.gamma(alpha, np.maximum(mu, 0) / alpha)).astype(float)


def generate_pace_data(cfg: dict[str, Any]) -> PaceData:
    """Simulate the full booking history, including not-yet-observed future snapshots."""
    n, max_lead = int(cfg["n_stay_days"]), int(cfg["max_lead"])
    history, base_cap = int(cfg["history_days"]), float(cfg["capacity"])
    if not 0 < history < n:
        raise ValueError("history_days must be between 1 and n_stay_days - 1")
    if base_cap <= 0:
        raise ValueError("capacity must be positive")
    rng = np.random.default_rng(int(cfg["seed"]))
    dates = np.datetime64(cfg["start_date"], "D") + np.arange(n)
    dow = (dates.astype("int64") + 3) % 7  # 1970-01-01 was a Thursday
    day = np.arange(n)

    ren_cfg, comp_cfg, ev_cfg = cfg["renovation"], cfg["competitor"], cfg["events"]
    renovation = (bool(ren_cfg["enabled"]) & (day >= ren_cfg["start_day"])
                  & (day < ren_cfg["start_day"] + ren_cfg["duration"])).astype(float)
    competitor = (bool(comp_cfg["enabled"]) & (day >= comp_cfg["start_day"])).astype(float)
    event = np.zeros(n)
    if ev_cfg["enabled"]:
        for start in ev_cfg["start_days"]:
            event[(day >= start) & (day < start + ev_cfg["duration"])] = 1.0
    capacity = np.round(base_cap * np.where(renovation > 0, 0.70, 1.0))

    n_seg, n_steps = len(SEGMENTS), max_lead + 1
    leads = max_lead - np.arange(n_steps)
    profile = _lead_profiles(max_lead)[:, leads]  # (M, T)
    competitor_effect = np.array([0.86, 0.82, 0.97, 0.98, 0.95])
    demand = (base_cap * 0.88 * _SHARE[None, :] * _DOW[:, dow].T
              * np.exp(rng.normal(0, 0.10, (n, 1)))
              * np.where(renovation > 0, 0.78, 1.0)[:, None]
              * np.where(event > 0, 1.50, 1.0)[:, None]
              * np.where(competitor[:, None] > 0, competitor_effect, 1.0))
    mu_arrival = demand[:, :, None] * profile[None]

    hazard = np.repeat(_HAZARD[:, None], n_steps, axis=1)
    hazard[1, (leads >= 1) & (leads <= 7)] *= 4.0  # late OTA cancellations
    hazard[3, (leads >= 30) & (leads <= 60)] *= 8.0  # group block wash

    shape = (n, n_seg, n_steps)
    arrivals, cancels, otb = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    sold_out, unconstrained, mu_cancel = np.zeros(shape, bool), np.zeros(shape), np.zeros(shape)
    on_books = np.zeros((n, n_seg))
    for t in range(n_steps):
        mu = mu_arrival[:, :, t].copy()
        # Group business is lumpy: usually nothing, occasionally a block.
        block = rng.random(n) < 0.15
        mu[:, 3] = np.where(block, mu[:, 3] / 0.15, 0.0)
        raw = _negbin(rng, mu, 8.0)
        unconstrained[:, :, t] = raw
        room_left = np.maximum(capacity * 1.15 - on_books.sum(axis=1), 0.0)
        requested = raw.sum(axis=1)
        scale = np.where(requested > room_left, room_left / np.maximum(requested, 1.0), 1.0)
        booked = np.floor(raw * scale[:, None])
        sold_out[:, :, t] = (scale < 1.0)[:, None]
        mu_cancel[:, :, t] = hazard[:, t] * (on_books + 0.5 * booked)
        cancelled = np.minimum(_negbin(rng, mu_cancel[:, :, t], 10.0), on_books + booked)
        on_books = on_books + booked - cancelled
        arrivals[:, :, t], cancels[:, :, t], otb[:, :, t] = booked, cancelled, on_books

    adr_dow = np.array([1.00, 1.01, 1.01, 1.00, 1.08, 1.10, 0.96])
    adr = (_BASE_ADR[None, :] * adr_dow[dow][:, None]
           * np.where(event > 0, 1.28, 1.0)[:, None]
           * np.where(renovation > 0, 0.92, 1.0)[:, None]
           * np.where(competitor > 0, 0.95, 1.0)[:, None])[:, :, None]
    adr = adr * (1.0 + 0.08 * (1.0 - leads / max_lead))[None, None, :]
    adr = np.round(adr * np.exp(rng.normal(0, 0.05, shape)), 2)

    return PaceData(dates=dates, asof_index=history - 1, dow=dow, capacity=capacity,
                    renovation=renovation, competitor=competitor, event=event,
                    arrivals=arrivals, cancels=cancels, otb=otb, adr=adr, sold_out=sold_out,
                    mu_arrival=mu_arrival, mu_cancel=mu_cancel,
                    unconstrained_arrivals=unconstrained)
