"""GPU XGBoost and LightGBM: Tweedie for room nights, Huber for ADR."""
import warnings

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from config import settings
from src.features.engineering import FEATURE_NAMES

warnings.filterwarnings("ignore", message=".*mismatched devices.*")


class XGBDemand:
    name = "xgboost"

    def __init__(self, device: str = "cpu", **overrides):
        self.model = xgb.XGBRegressor(
            tree_method="hist", device=device, objective="reg:tweedie",
            tweedie_variance_power=settings.TWEEDIE_POWER, random_state=settings.SEED,
            **{**settings.XGB_PARAMS, **overrides})

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(self.model.predict(x), 0.0).astype(np.float64)

    def save(self, path):
        self.model.save_model(str(path))


class LGBDemand:
    name = "lightgbm"

    def __init__(self, device: str = "cpu", **overrides):
        self.model = lgb.LGBMRegressor(
            device=device, objective="tweedie", tweedie_variance_power=settings.TWEEDIE_POWER,
            random_state=settings.SEED, verbosity=-1, **{**settings.LGB_PARAMS, **overrides})

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.maximum(self.model.predict(x), 0.0)

    def save(self, path):
        self.model.booster_.save_model(str(path))


class XGBRate:
    """ADR regressor with Huber loss on the ratio to the recent same-weekday pickup ADR."""

    col = FEATURE_NAMES.index("exp_adr")

    def __init__(self, device: str = "cpu", **overrides):
        self.model = xgb.XGBRegressor(
            tree_method="hist", device=device, objective="reg:pseudohubererror", huber_slope=0.05,
            base_score=1.0, random_state=settings.SEED, **{**settings.XGB_PARAMS, **overrides})
        self.fallback = 150.0

    def _reference(self, x: np.ndarray) -> np.ndarray:
        ref = x[:, self.col].astype(np.float64)
        return np.where(ref > 1.0, ref, self.fallback)

    def fit(self, x: np.ndarray, adr: np.ndarray, rooms: np.ndarray):
        self.fallback = float(np.median(adr))
        self.model.fit(x, adr / self._reference(x), sample_weight=np.sqrt(rooms))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(self.model.predict(x), 0.0) * self._reference(x)

    def save(self, path):
        self.model.save_model(str(path))
