"""Synthetic PMS booking snapshots on the (stay_date, days_to_arrival) surface.

Arrays are indexed [series, stay_date, lead] where lead = days to arrival (0..90)
and series = property x market_segment. lead 0 is the final (arrival-day) position.
"""
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np


@dataclass
class Panel:
    properties: list
    segments: list
    capacity: np.ndarray      # [P]
    dates: np.ndarray         # [D] datetime64[D]
    otb: np.ndarray           # [S, D, L] observed (capacity-censored) rooms on books
    revenue: np.ndarray       # [S, D, L] observed revenue on books
    otb_true: np.ndarray      # [S, D, L] uncensored demand (ground truth, never used to train)
    bar: np.ndarray           # [P, D, L] published best available rate
    event: np.ndarray         # [P, D] citywide event flag
    censored: np.ndarray      # [S, D] property sold out and this series lost demand
    full_lead: np.ndarray     # [P, D] lead at which the property filled, -1 if never

    @property
    def n_series(self) -> int:
        return len(self.properties) * len(self.segments)

    def series_index(self, property_id: str, segment: str) -> int:
        return self.properties.index(property_id) * len(self.segments) + self.segments.index(segment)

    def prop_of(self, s):
        return np.asarray(s) // len(self.segments)

    def seg_of(self, s):
        return np.asarray(s) % len(self.segments)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{f.name: np.asarray(getattr(self, f.name)) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> "Panel":
        with np.load(path, allow_pickle=False) as z:
            data = {f.name: z[f.name] for f in fields(cls)}
        data["properties"] = [str(x) for x in data["properties"]]
        data["segments"] = [str(x) for x in data["segments"]]
        return cls(**data)

    def copy(self) -> "Panel":
        return replace(self, **{f.name: getattr(self, f.name).copy() for f in fields(self)
                                if isinstance(getattr(self, f.name), np.ndarray)})


def booking_fraction(lead: np.ndarray, mid: float, width: float) -> np.ndarray:
    """Share of final demand on books `lead` days before arrival (1.0 at lead 0)."""
    raw = 1.0 / (1.0 + np.exp((lead - mid) / width))
    return raw / raw[0]


def _event_calendar(rng, n_days: int, per_year: int) -> np.ndarray:
    flag = np.zeros(n_days, dtype=np.float32)
    for year_start in range(0, n_days, 365):
        for start in rng.choice(360, size=per_year, replace=False) + year_start:
            flag[start:start + rng.integers(2, 5)] = 1.0
    return flag


def generate_panel(cfg: dict) -> Panel:
    rng = np.random.default_rng(cfg["seed"])
    n_days, n_lead = cfg["data"]["n_days"], cfg["data"]["max_lead"] + 1
    dates = np.datetime64(cfg["data"]["start_date"], "D") + np.arange(n_days) * np.timedelta64(1, "D")
    props, segs = list(cfg["properties"]), list(cfg["segments"])
    n_p, n_s = len(props), len(segs)
    dow = (dates.astype("int64") + 3) % 7  # Monday = 0
    doy = (dates - dates.astype("datetime64[Y]")).astype(int)
    leads = np.arange(n_lead)

    shape = (n_p * n_s, n_days, n_lead)
    otb, revenue, otb_true = (np.zeros(shape, dtype=np.float32) for _ in range(3))
    bar = np.zeros((n_p, n_days, n_lead), dtype=np.float32)
    event = np.zeros((n_p, n_days), dtype=np.float32)
    censored = np.zeros((n_p * n_s, n_days), dtype=bool)
    full_lead = -np.ones((n_p, n_days), dtype=np.int16)

    fraction = np.stack([booking_fraction(leads, cfg["segments"][s]["curve_mid"],
                                          cfg["segments"][s]["curve_width"]) for s in segs])
    wash = np.array([cfg["segments"][s]["wash"] for s in segs])
    rate = np.array([cfg["segments"][s]["rate_factor"] for s in segs])
    dynamic = np.array([cfg["segments"][s]["dynamic"] for s in segs])
    elasticity = np.array([cfg["segments"][s]["elasticity"] for s in segs])

    for p, name in enumerate(props):
        pc = cfg["properties"][name]
        cap = pc["capacity"]
        mix = np.array([pc["mix"][s] for s in segs])
        event[p] = _event_calendar(rng, n_days, pc["events_per_year"])
        season = (1 + pc["annual_amp"] * np.cos(2 * np.pi * (doy - pc["annual_peak_day"]) / 365.25)
                  + 0.04 * np.sin(4 * np.pi * doy / 365.25))
        weekday = np.array(pc["dow"])[dow]
        # AR(1) market noise shared across segments, plus an exogenous price shock for elasticity.
        shock = np.zeros(n_days)
        for d in range(1, n_days):
            shock[d] = 0.6 * shock[d - 1] + rng.normal(0, 0.06)
        price_shock = rng.normal(0, 0.08, n_days)
        trend = 1 + 0.002 * np.arange(n_days) / 30
        level = cap * pc["occupancy_target"] * season * weekday * np.exp(shock) * trend

        for d in range(n_days):
            uplift = 1 + pc["event_uplift"] * event[p, d] * rng.uniform(0.7, 1.3)
            demand = (level[d] * uplift * mix * np.exp(elasticity * price_shock[d])
                      * rng.lognormal(0, 0.10, n_s))
            expected_prop = cap * pc["occupancy_target"] * season[d] * weekday[d] * uplift
            ref = pc["base_rate"] * season[d] ** 1.3 * (1 + 0.12 * event[p, d]) * np.exp(price_shock[d])
            rooms, money = np.zeros(n_s), np.zeros(n_s)
            curve, money_curve = np.zeros((n_s, n_lead)), np.zeros((n_s, n_lead))
            for t in range(n_lead - 1, -1, -1):
                first = t == n_lead - 1
                # Revenue-management view at lead t: pace-adjusted projected occupancy drives BAR.
                pace = 1.0 if first else rooms.sum() / max(expected_prop * float(mix @ fraction[:, t + 1]), 1.0)
                weight = 1 - t / n_lead
                projected = expected_prop / cap * ((1 - weight) + weight * pace)
                compression = 0.55 / (1 + np.exp(-(projected - 0.97) / 0.06))
                bar_t = ref * (1 + compression) * (1 + 0.04 * (1 - t / n_lead))
                bar[p, d, t] = bar_t
                gain = demand * (fraction[:, t] - (0 if first else fraction[:, t + 1]))
                survive = np.maximum((1 - wash) ** t, 0.4)  # gross up bookings for later cancellations
                new = rng.poisson(np.maximum(gain / survive, 0))
                lost = np.zeros(n_s) if first else rng.binomial(rooms.astype(int), wash)
                adr_otb = np.divide(money, rooms, out=np.zeros(n_s), where=rooms > 0)
                price = np.where(dynamic, bar_t, ref * 1.02) * rate * rng.normal(1, 0.02, n_s)
                rooms = rooms - lost + new
                money = np.maximum(money - lost * adr_otb + new * price, 0)
                curve[:, t] = rooms
                money_curve[:, t] = money

            rows = slice(p * n_s, (p + 1) * n_s)
            otb_true[rows, d] = curve
            total = curve.sum(axis=0)
            hit = np.nonzero(total >= cap)[0]
            if hit.size:  # largest lead = first moment the property fills
                t_full = int(hit.max())
                full_lead[p, d] = t_full
                at_full = curve[:, t_full] * cap / total[t_full]
                frozen = np.floor(at_full)
                order = np.argsort(-(at_full - frozen))
                frozen[order[: int(cap - frozen.sum())]] += 1
                adr = np.divide(money_curve[:, t_full], curve[:, t_full], out=np.zeros(n_s),
                                where=curve[:, t_full] > 0)
                censored[rows, d] = curve[:, 0] > frozen
                curve = curve.copy()
                curve[:, : t_full + 1] = frozen[:, None]
                money_curve[:, : t_full + 1] = (frozen * adr)[:, None]
            otb[rows, d] = curve
            revenue[rows, d] = money_curve

    capacity = np.array([cfg["properties"][p]["capacity"] for p in props], dtype=np.float32)
    return Panel(props, segs, capacity, dates, otb, revenue, otb_true, bar, event, censored, full_lead)
