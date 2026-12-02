"""GPU XGBoost pace model (quantile), marginal pickup ADR model and LightGBM comparison."""
import time

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from src.config import QUANTILES
from src.features.pace_features import FEATURE_NAMES, build_features
from src.utils.gpu_utils import xgb_device
from src.utils.logger import get_logger, log_event

log = get_logger("gbm")
COMP_PICKUP = FEATURE_NAMES.index("comp_pickup_to_target")


def training_samples(frame, train_idx, leads_per_sample, rng):
    """(s, d, t, target_lead) rows; half the targets are arrival day."""
    n_s = frame.panel.n_series
    max_lead = frame.panel.otb.shape[2] - 1
    s = np.repeat(np.arange(n_s), len(train_idx) * leads_per_sample)
    d = np.tile(np.repeat(train_idx, leads_per_sample), n_s)
    t = rng.integers(1, max_lead + 1, len(s))
    focus = rng.random(len(s)) < 0.25
    t[focus] = rng.choice([90, 60, 30, 14, 7], focus.sum())
    target = np.where(rng.random(len(s)) < 0.5, 0, (rng.random(len(s)) * t).astype(int))
    return s, d, t, target


def _load_booster(path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"device": xgb_device()})
    return booster


class PaceXGBoost:
    """Predicts pickup beyond the comparable additive pickup, at three quantiles."""

    def __init__(self, booster):
        self.booster = booster

    @classmethod
    def fit(cls, frame, train_idx, cfg, seed=0, tag="final"):
        rng = np.random.default_rng(seed)
        s, d, t, target = training_samples(frame, train_idx, cfg["leads_per_sample"], rng)
        x = build_features(frame, s, d, t, target)
        y = frame.otb_star[s, d, target] - frame.panel.otb[s, d, t] - x[:, COMP_PICKUP]
        params = {"objective": "reg:quantileerror", "quantile_alpha": np.array(QUANTILES),
                  "max_depth": cfg["max_depth"], "learning_rate": cfg["learning_rate"],
                  "subsample": cfg["subsample"], "colsample_bytree": cfg["colsample_bytree"],
                  "min_child_weight": cfg["min_child_weight"], "seed": seed,
                  "device": xgb_device(), "tree_method": "hist"}
        start = time.time()
        dtrain = xgb.QuantileDMatrix(x, y, feature_names=FEATURE_NAMES)
        booster = xgb.train(params, dtrain, num_boost_round=cfg["n_estimators"])
        log_event("training_metrics.jsonl", "model_trained", model="xgboost_pace", tag=tag,
                  device=params["device"], seconds=round(time.time() - start, 2), samples=len(s))
        log.info("xgboost pace [%s] %d rows %.1fs on %s", tag, len(s), time.time() - start, params["device"])
        return cls(booster)

    def predict_rows(self, frame, s, d, t, target) -> np.ndarray:
        x = build_features(frame, s, d, t, target)
        out = self.booster.predict(xgb.DMatrix(x, feature_names=FEATURE_NAMES)).reshape(len(x), -1)
        rooms = out + x[:, COMP_PICKUP][:, None] + frame.panel.otb[s, d, t][:, None]
        return np.maximum(np.sort(rooms, axis=1), 0.0)

    def predict(self, frame, s, d, t, targets=None) -> np.ndarray:
        """Rooms trajectory [n, L, Q]. `targets` limits which leads are scored."""
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        observed = frame.panel.otb[s, d]
        out = np.repeat(observed[..., None], len(QUANTILES), axis=2).astype(np.float32)
        wanted = np.arange(observed.shape[1]) if targets is None else np.asarray(targets)
        rows, cols = np.nonzero(wanted[None, :] < t[:, None])
        if rows.size:
            leads = wanted[cols]
            out[rows, leads] = self.predict_rows(frame, s[rows], d[rows], t[rows], leads)
        return out

    def save(self, path):
        self.booster.save_model(path)

    @classmethod
    def load(cls, path):
        return cls(_load_booster(path))


class MarginalADRModel:
    """ADR of rooms picked up between cutoff t and arrival, modelled as a ratio to published BAR."""

    def __init__(self, booster):
        self.booster = booster

    @staticmethod
    def targets(panel, s, d, t):
        rooms = panel.otb[s, d, 0] - panel.otb[s, d, t]
        money = panel.revenue[s, d, 0] - panel.revenue[s, d, t]
        valid = (rooms >= 2) & (money > 0)
        adr = np.divide(money, rooms, out=np.zeros_like(money), where=valid)
        ratio = adr / panel.bar[panel.prop_of(s), d, t]
        valid &= (ratio > 0.3) & (ratio < 2.0)
        return ratio, rooms, valid

    @classmethod
    def fit(cls, frame, train_idx, cfg, seed=0, tag="final"):
        rng = np.random.default_rng(seed + 1)
        s, d, t, _ = training_samples(frame, train_idx, cfg["leads_per_sample"], rng)
        ratio, rooms, valid = cls.targets(frame.panel, s, d, t)
        s, d, t = s[valid], d[valid], t[valid]
        x = build_features(frame, s, d, t, np.zeros_like(t))
        params = {"objective": "reg:squarederror", "max_depth": 6, "learning_rate": cfg["learning_rate"],
                  "subsample": cfg["subsample"], "colsample_bytree": cfg["colsample_bytree"],
                  "min_child_weight": 20, "seed": seed, "device": xgb_device(), "tree_method": "hist"}
        start = time.time()
        dtrain = xgb.QuantileDMatrix(x, ratio[valid], weight=np.minimum(rooms[valid], 40),
                                     feature_names=FEATURE_NAMES)
        booster = xgb.train(params, dtrain, num_boost_round=cfg["n_estimators"])
        log_event("training_metrics.jsonl", "model_trained", model="xgboost_marginal_adr", tag=tag,
                  device=params["device"], seconds=round(time.time() - start, 2), samples=int(valid.sum()))
        return cls(booster)

    def predict(self, frame, s, d, t) -> np.ndarray:
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        x = build_features(frame, s, d, t, np.zeros_like(t))
        ratio = self.booster.predict(xgb.DMatrix(x, feature_names=FEATURE_NAMES))
        return ratio * frame.panel.bar[frame.panel.prop_of(s), d, t]

    def save(self, path):
        self.booster.save_model(path)

    @classmethod
    def load(cls, path):
        return cls(_load_booster(path))


class PaceLightGBM:
    """Median-pickup LightGBM comparison model: OpenCL GPU when available, else CPU histograms."""

    def __init__(self, booster, device="unknown"):
        self.booster, self.device = booster, device

    @classmethod
    def fit(cls, frame, train_idx, cfg, seed=0, tag="final"):
        rng = np.random.default_rng(seed + 2)
        s, d, t, target = training_samples(frame, train_idx, cfg["leads_per_sample"], rng)
        x = build_features(frame, s, d, t, target)
        y = frame.otb_star[s, d, target] - frame.panel.otb[s, d, t] - x[:, COMP_PICKUP]
        params = {"objective": "quantile", "alpha": 0.5, "learning_rate": cfg["learning_rate"],
                  "num_leaves": 127, "min_data_in_leaf": 40, "feature_fraction": cfg["colsample_bytree"],
                  "bagging_fraction": cfg["subsample"], "bagging_freq": 1, "seed": seed, "verbosity": -1}
        start = time.time()
        try:
            device = "gpu"
            booster = lgb.train({**params, "device_type": "gpu"}, lgb.Dataset(x, y),
                                num_boost_round=cfg["n_estimators"])
        except lgb.basic.LightGBMError as exc:
            device = "cpu"
            log.warning("LightGBM GPU unavailable (%s); using CPU histograms", exc)
            log_event("training_metrics.jsonl", "lightgbm_gpu_fallback", reason=str(exc))
            booster = lgb.train({**params, "device_type": "cpu"}, lgb.Dataset(x, y),
                                num_boost_round=cfg["n_estimators"])
        log_event("training_metrics.jsonl", "model_trained", model="lightgbm_pace", tag=tag, device=device,
                  seconds=round(time.time() - start, 2), samples=len(s))
        return cls(booster, device)

    def predict_final(self, frame, s, d, t) -> np.ndarray:
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        x = build_features(frame, s, d, t, np.zeros_like(t))
        pickup = self.booster.predict(x) + x[:, COMP_PICKUP]
        return np.maximum(frame.panel.otb[s, d, t] + pickup, 0.0)

    def save(self, path):
        self.booster.save_model(str(path))
