"""Read saved artifacts and answer forecast, reconcile and scenario requests."""
import json
import threading
from pathlib import Path

import numpy as np

from config import settings
from src.reconciliation import hierarchy as H
from src.reconciliation.mint import METHODS, reconcile, reconcile_pickup
from src.reconciliation.volume_rate import coherence_audit, volume_rate

BOTTOM = slice(H.N_NODES - H.N_BOTTOM, H.N_NODES)


class NotTrainedError(RuntimeError):
    pass


class ForecastService:
    def __init__(self, artifact_dir: Path | None = None):
        self.dir = Path(artifact_dir or settings.ARTIFACT_DIR)
        self._lock = threading.Lock()
        self._stamp = None
        self._cache = None

    def ready(self) -> bool:
        return all((self.dir / f).exists()
                   for f in ("meta.json", "metrics.json", "forecast.npz", "covariance.npz"))

    def load(self) -> dict:
        """Load artifacts, reloading automatically after a retrain."""
        if not self.ready():
            raise NotTrainedError("No trained model found. POST /api/v1/train first.")
        stamp = (self.dir / "meta.json").stat().st_mtime_ns
        with self._lock:
            if stamp != self._stamp:
                with np.load(self.dir / "forecast.npz") as f, np.load(self.dir / "covariance.npz") as c:
                    cache = {k: f[k] for k in f.files}
                    bands = range(len(settings.HORIZON_BANDS))
                    cache["w"] = [c[f"w{i}"] for i in bands]
                    cache["p"] = [c[f"p{i}"] for i in bands]
                cache["meta"] = json.loads((self.dir / "meta.json").read_text())
                cache["metrics"] = json.loads((self.dir / "metrics.json").read_text())
                self._cache, self._stamp = cache, stamp
            return self._cache

    # ---- forecasting -------------------------------------------------------------
    def _select(self, art: dict, start_date, end_date) -> np.ndarray:
        dates = art["stay_dates"]
        first, last = str(dates[0]), str(dates[-1])
        start, end = start_date or first, end_date or str(dates[min(29, len(dates) - 1)])
        if start > end:
            raise ValueError("start_date must not be after end_date")
        if start < first or end > last:
            raise ValueError(f"dates must lie within {first} .. {last}")
        return np.nonzero((dates >= start) & (dates <= end))[0]

    def _coherent(self, art, idx, base_pickup, method):
        """Final (rn, rev, adr) [21, H] from base pickup [H, 21]."""
        pickup = reconcile_pickup(base_pickup, art["horizons"][idx], method, art["w"], art["p"])
        rooms = art["otb"][idx][:, BOTTOM] + pickup[:, BOTTOM]
        money = art["otb_rev"][idx][:, BOTTOM] + pickup[:, BOTTOM] * art["adr"][idx][:, BOTTOM]
        return volume_rate(rooms.T, money.T)

    @staticmethod
    def _base(art, idx, base_pickup):
        """Incoherent node-by-node (rn, rev, adr)."""
        rn = (art["otb"][idx] + base_pickup).T
        rev = (art["otb_rev"][idx] + base_pickup * art["adr"][idx]).T
        return rn, rev, rev / np.maximum(rn, 1e-4)

    @staticmethod
    def _property_summary(art, idx, rn, rev) -> list:
        capacity = art["meta"]["capacity"]
        out = []
        for j, i in enumerate(idx):
            demand = float(rn[0, j])
            sold = min(demand, capacity)
            revenue = float(rev[0, j]) * (sold / demand if demand > 0 else 0.0)
            occupancy = sold / capacity
            level, advice = settings.staffing_level(occupancy)
            out.append({
                "date": str(art["stay_dates"][i]), "unconstrained_demand": demand,
                "rooms_sold": sold, "occupancy": occupancy, "revpar": revenue / capacity,
                "adr": revenue / sold if sold > 0 else 0.0, "on_books": float(art["otb"][i, 0]),
                "turned_away": max(demand - capacity, 0.0), "staffing_level": level,
                "staffing_action": advice,
            })
        return out

    def forecast(self, start_date=None, end_date=None, method: str = "mint") -> dict:
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        art = self.load()
        idx = self._select(art, start_date, end_date)
        base_pickup = art["base_pickup"][idx]
        rn, rev, adr = self._coherent(art, idx, base_pickup, method)
        b_rn, b_rev, b_adr = self._base(art, idx, base_pickup)
        records = []
        for j, i in enumerate(idx):
            for n, node in enumerate(H.NODE_NAMES):
                records.append({
                    "date": str(art["stay_dates"][i]), "horizon": int(art["horizons"][i]), "node": node,
                    "level": H.LEVEL_NAMES[int(H.NODE_LEVEL[n])],
                    "on_books": float(art["otb"][i, n]),
                    "room_nights": float(rn[n, j]), "adr": float(adr[n, j]), "revenue": float(rev[n, j]),
                    "base_room_nights": float(b_rn[n, j]), "base_adr": float(b_adr[n, j]),
                    "base_revenue": float(b_rev[n, j]),
                })
        return {
            "method": method, "forecast_origin": art["meta"]["forecast_origin"],
            "capacity": art["meta"]["capacity"], "records": records,
            "property": self._property_summary(art, idx, rn, rev),
            "audit": {"reconciled": coherence_audit(rn, rev, adr),
                      "base": coherence_audit(b_rn, b_rev, b_adr)},
        }

    def reconcile_custom(self, base: dict, method: str = "mint", horizon: int = settings.MAX_HORIZON) -> dict:
        """Reconcile caller-supplied base room nights for the nodes open at `horizon`."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        art = self.load()
        band = H.band_of(horizon)
        rows, cols, s_red = H.open_structure(horizon)
        names = [H.NODE_NAMES[r] for r in rows]
        missing = [n for n in names if n not in base]
        unknown = [n for n in base if n not in names]
        if missing or unknown:
            raise ValueError(f"base needs exactly these nodes: {names}; missing {missing}, unknown {unknown}")
        lengths = {len(np.atleast_1d(base[n])) for n in names}
        if len(lengths) != 1:
            raise ValueError("all nodes need the same number of values")
        y = np.array([np.atleast_1d(base[n]) for n in names], dtype=np.float64)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("base values must be finite and non-negative")
        out = reconcile(y, s_red, method, w=art["w"][band], proportions=art["p"][band])
        return {"method": method, "horizon": horizon,
                "reconciled": {n: out[i].tolist() for i, n in enumerate(names)},
                "max_coherence_error": float(np.abs(out - s_red @ out[-len(cols):]).max())}

    # ---- scenarios ---------------------------------------------------------------
    def simulate_scenario(self, shocks: list, start_date=None, end_date=None, method: str = "mint") -> dict:
        """Shock chosen bottom cells (and their ancestors by the same amount), then re-reconcile."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        if not shocks:
            raise ValueError("shocks must be a non-empty list")
        art = self.load()
        idx = self._select(art, start_date, end_date)
        base_pickup = art["base_pickup"][idx]

        multiplier = np.ones(H.N_BOTTOM)
        for shock in shocks:
            segment, bucket = shock.get("segment", "All"), shock.get("bucket", "All")
            if segment != "All" and segment not in settings.SEGMENTS:
                raise ValueError(f"unknown segment '{segment}'")
            if bucket != "All" and bucket not in settings.BUCKETS:
                raise ValueError(f"unknown bucket '{bucket}'")
            demand = float(shock.get("demand_pct", 0.0))
            rate = float(shock.get("competitor_rate_pct", 0.0))
            if not -100 <= demand <= 300 or not -90 <= rate <= 200:
                raise ValueError("demand_pct must be in [-100, 300], competitor_rate_pct in [-90, 200]")
            factor = max((1 + demand / 100) * (1 + settings.COMPETITOR_ELASTICITY * rate / 100), 0.0)
            for i, name in enumerate(H.BOTTOM_NAMES):
                s, b = name.split("|")
                if segment in ("All", s) and bucket in ("All", b):
                    multiplier[i] *= factor

        delta_bottom = base_pickup[:, BOTTOM] * (multiplier - 1.0)     # closed cells have zero pickup
        shocked = np.maximum(base_pickup + delta_bottom @ H.S.T, 0.0)
        before = self._coherent(art, idx, base_pickup, method)
        after = self._coherent(art, idx, shocked, method)

        nodes = []
        for n, node in enumerate(H.NODE_NAMES):
            row = {"node": node, "level": H.LEVEL_NAMES[int(H.NODE_LEVEL[n])]}
            for key, k in (("room_nights", 0), ("revenue", 1)):
                row[f"{key}_before"] = float(before[k][n].sum())
                row[f"{key}_after"] = float(after[k][n].sum())
                row[f"{key}_delta"] = row[f"{key}_after"] - row[f"{key}_before"]
            for key, r in (("adr_before", before), ("adr_after", after)):
                row[key] = float(r[1][n].sum() / max(r[0][n].sum(), 1e-4))
            nodes.append(row)
        affected = int((np.abs(delta_bottom) > 1e-9).sum())
        return {
            "method": method, "elasticity_assumption": settings.COMPETITOR_ELASTICITY,
            "affected_open_cells": affected,
            "warning": None if affected else
                "No open booking cells match this shock: those lead windows have already passed.",
            "nodes": nodes,
            "property_before": self._property_summary(art, idx, before[0], before[1]),
            "property_after": self._property_summary(art, idx, after[0], after[1]),
            "audit": coherence_audit(*after),
        }

    # ---- history and diagnostics -------------------------------------------------
    def history(self, days: int = 180) -> dict:
        art = self.load()
        s = slice(-max(1, min(days, len(art["history_dates"]))), None)
        return {
            "capacity": art["meta"]["capacity"],
            "dates": art["history_dates"][s].tolist(),
            "constrained": art["history_booked"][s, 0].tolist(),
            "unconstrained": art["history_unconstrained"][s, 0].tolist(),
            "true_demand": art["history_true"][s, 0].tolist(),
            "revenue": art["history_revenue"][s, 0].tolist(),
            "sellout": art["history_sellout"][s].tolist(),
        }

    def diagnostics(self, horizon: int = settings.MAX_HORIZON) -> dict:
        """Residual correlation implied by W_h for the band containing `horizon`."""
        art = self.load()
        band = H.band_of(horizon)
        rows, _, _ = H.open_structure(horizon)
        w = art["w"][band]
        sd = np.sqrt(np.diag(w))
        cov = art["meta"]["covariance"]
        return {"band": list(settings.HORIZON_BANDS[band]), "nodes": [H.NODE_NAMES[r] for r in rows],
                "correlation": (w / np.outer(sd, sd)).tolist(), "shrinkage": cov["shrinkage"][band],
                "residual_samples": cov["residual_samples"][band]}

    def flow(self) -> dict:
        """Stage-by-stage trace of the example dates and metrics over all test pairs."""
        art = self.load()
        path = self.dir / "flow.json"
        if not path.exists():
            raise NotTrainedError("These artifacts predate the end-to-end flow. Retrain the model.")
        return {**json.loads(path.read_text()), "metrics": art["metrics"], "meta": art["meta"]}

    def metrics(self) -> dict:
        art = self.load()
        return {**art["metrics"], "meta": art["meta"]}
