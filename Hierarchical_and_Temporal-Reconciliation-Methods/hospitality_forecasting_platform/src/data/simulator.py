"""Synthetic 2D booking curves: stay date x segment x lead day, with a hard capacity limit.

Demand is correlated through a property-wide shock, segment shocks and bucket shocks, so
on-the-books pace carries real information about remaining pickup.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import settings

N_LEAD = settings.MAX_LEAD + 1
SEG_SHARE = np.array([0.38, 0.24, 0.18, 0.20])
BUCKET_SHARE = np.array([[0.35, 0.35, 0.22, 0.08],   # Transient
                         [0.45, 0.35, 0.15, 0.05],   # Corporate
                         [0.05, 0.15, 0.40, 0.40],   # Group
                         [0.40, 0.35, 0.20, 0.05]])  # OTA
DOW_FACTOR = np.array([[0.85, 0.85, 0.90, 0.95, 1.20, 1.30, 0.95],   # Monday first
                       [1.20, 1.35, 1.35, 1.25, 0.80, 0.45, 0.60],
                       [0.95, 1.05, 1.10, 1.10, 1.05, 0.95, 0.80],
                       [0.85, 0.85, 0.90, 0.95, 1.20, 1.30, 0.95]])
SEASON_AMP = np.array([0.22, 0.08, 0.15, 0.20])
BASE_RATE = np.array([185.0, 165.0, 140.0, 155.0])
LEAD_RATE = np.array([1.12, 1.03, 0.97, 0.92])
MEAN_DEMAND = 200.0


@dataclass
class Panel:
    dates: np.ndarray          # [D] datetime64[D]: history, then `horizon` future dates
    n_hist: int
    holiday: np.ndarray        # [D] 0/1
    event: np.ndarray          # [D] 0/1
    demand: np.ndarray         # [D, 4, L] true unconstrained bookings by lead day
    demand_rev: np.ndarray     # [D, 4, L] revenue of the true demand
    booked: np.ndarray         # [D, 4, L] accepted (capacity-constrained) bookings
    revenue: np.ndarray        # [D, 4, L] accepted revenue
    sellout_lead: np.ndarray   # [D] lead day the house filled, -1 if it never did
    capacity: int


def calendar_flags(dates: pd.DatetimeIndex):
    md = np.asarray(dates.month * 100 + dates.day)
    holiday = (md >= 1223) | (md <= 102) | ((md >= 701) & (md <= 705)) | ((md >= 1125) & (md <= 1128))
    week = dates.isocalendar().week.to_numpy().astype(int)
    event = np.isin(week, [11, 24, 38]) & (np.asarray(dates.dayofweek) >= 2)
    return holiday.astype(np.int8), event.astype(np.int8)


def lead_profile() -> np.ndarray:
    """[4 segments, L] share of a segment's demand arriving at each lead day; rows sum to 1."""
    out = np.zeros((4, N_LEAD))
    for b, (lo, hi) in enumerate(settings.BUCKET_BOUNDS):
        shape = np.exp(-np.arange(hi - lo + 1) / max((hi - lo) * 0.7, 1))
        out[:, lo:hi + 1] = BUCKET_SHARE[:, b:b + 1] * shape / shape.sum()
    return out


def apply_capacity(demand: np.ndarray, capacity: int):
    """Accept bookings from the longest lead down until the house is full."""
    by_lead = demand.sum(axis=1)[:, ::-1]                  # [D, L], longest lead first
    cumulative = np.cumsum(by_lead, axis=1)
    accepted = np.minimum(cumulative, capacity) - np.minimum(cumulative - by_lead, capacity)
    ratio = (accepted / np.maximum(by_lead, 1e-9))[:, ::-1]
    full = cumulative >= capacity
    sellout = np.where(full.any(axis=1), settings.MAX_LEAD - full.argmax(axis=1), -1)
    return demand * ratio[:, None, :], sellout


def simulate(n_days: int = settings.N_DAYS, capacity: int = settings.CAPACITY,
             horizon: int = settings.MAX_HORIZON, seed: int = settings.SEED,
             history_end: str = settings.HISTORY_END) -> Panel:
    rng = np.random.default_rng(seed)
    total_days = n_days + horizon
    start = pd.Timestamp(history_end) - pd.Timedelta(days=n_days - 1)
    dates = pd.date_range(start, periods=total_days, freq="D")
    holiday, event = calendar_flags(dates)
    doy, dow = np.asarray(dates.dayofyear), np.asarray(dates.dayofweek)

    annual = np.sin(2 * np.pi * (doy - 105) / 365.25)[:, None]
    trend = 1.0 + 0.03 * np.arange(total_days)[:, None] / 365.25
    # Capacity scales demand so any property size sells out at a similar frequency.
    mean_demand = MEAN_DEMAND * capacity / settings.CAPACITY
    level = (mean_demand * SEG_SHARE * DOW_FACTOR[:, dow].T * (1 + SEASON_AMP * annual) * trend
             * (1 + 0.20 * event[:, None]) * (1 + holiday[:, None] * np.array([0.18, -0.45, -0.25, 0.12])))

    shared = np.zeros(total_days)
    for t in range(1, total_days):
        shared[t] = 0.55 * shared[t - 1] + rng.normal(0, 0.09)
    level = level * np.exp(shared[:, None] + rng.normal(0, 0.10, (total_days, 4)))

    bucket_noise = np.exp(rng.normal(0, 0.12, (total_days, 4, len(settings.BUCKETS))))
    lead_bucket = np.searchsorted([hi for _, hi in settings.BUCKET_BOUNDS], np.arange(N_LEAD))
    lam = level[:, :, None] * lead_profile()[None] * bucket_noise[:, :, lead_bucket]
    demand = rng.poisson(lam).astype(np.float64)

    pressure = np.clip(demand.sum(axis=(1, 2)) / capacity, 0.4, 1.4)
    date_rate = ((1 + 0.12 * annual[:, 0]) * (1 + 0.25 * (pressure - 0.8))
                 * (1 + 0.06 * np.isin(dow, [4, 5])) * (1 + 0.10 * event) * trend[:, 0])
    rate = (BASE_RATE[None, :, None] * LEAD_RATE[lead_bucket][None, None, :] * date_rate[:, None, None]
            * np.exp(rng.normal(0, 0.04, (total_days, 4, 1))))

    booked, sellout = apply_capacity(demand, capacity)
    return Panel(dates=dates.to_numpy().astype("datetime64[D]"), n_hist=n_days, holiday=holiday,
                 event=event, demand=demand, demand_rev=demand * rate, booked=booked,
                 revenue=booked * rate, sellout_lead=sellout, capacity=capacity)
