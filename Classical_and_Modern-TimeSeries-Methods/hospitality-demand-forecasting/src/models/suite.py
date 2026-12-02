"""All model tiers trained and served behind one interface."""
import json

import numpy as np

from src.config import QUANTILES
from src.data.unconstraining import EMModel
from src.features.pace_features import Frame
from src.models import classical_pickup
from src.models.global_deep_ts import DeepForecaster
from src.models.gradient_boost_model import MarginalADRModel, PaceLightGBM, PaceXGBoost
from src.models.reconciliation import shrinkage_covariance, summing_matrix
from src.models.stay_date_baseline import FourierBaseline, baseline_trajectory

POINT_MODELS = ("additive_pickup", "mult_pickup", "fourier", "lightgbm")
QUANTILE_MODELS = ("nhits", "tft", "xgboost")
ENSEMBLE_MEMBERS = ("nhits", "tft", "xgboost", "mult_pickup")
ALL_MODELS = ("additive_pickup", "mult_pickup", "fourier", "nhits", "tft", "xgboost", "lightgbm", "ensemble")


def aggregate_events(event: np.ndarray, n_segs: int) -> np.ndarray:
    """Event rows for the aggregate levels (portfolio, then properties)."""
    return np.vstack([event.mean(axis=0, keepdims=True), event])


class ModelSuite:
    def __init__(self, eval_leads):
        self.eval_leads = list(eval_leads)
        self.em = self.fourier = self.fourier_top = None
        self.nhits = self.tft = self.xgb = self.adr = self.lgbm = None
        self.resid_q = {}        # model -> [n_leads, S, 2] (q10, q90 offsets in rooms)
        self.weights = None      # [n_leads, n_members]
        self.mint_w = None       # [n_leads, M, M]

    def lead_index(self, t) -> np.ndarray:
        """Nearest evaluated lead for each cutoff."""
        leads = np.array(self.eval_leads)
        return np.abs(np.asarray(t)[:, None] - leads[None, :]).argmin(axis=1)

    def frame(self, panel, n_history=None) -> Frame:
        n = len(panel.dates) if n_history is None else n_history
        return Frame(panel, self.em.unconstrain(panel), n)

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, panel, cfg, fit_idx, val_idx, tag="final"):
        """Fit on `fit_idx`; calibrate intervals, ensemble weights and MinT on `val_idx`."""
        suite = cls(cfg["backtest"]["eval_leads"])
        seed = cfg["seed"]
        history = np.arange(0, fit_idx.max() + 1)
        suite.em = EMModel.fit(panel, history)
        frame = suite.frame(panel)
        n = frame.n_history
        n_segs = len(panel.segments)
        n_props = len(panel.properties)

        events = np.repeat(panel.event, n_segs, axis=0)
        suite.fourier = FourierBaseline().fit(panel.dates, frame.otb_star[..., 0], events, history, n)
        s_mat = summing_matrix(n_props, n_segs)
        top = s_mat[: 1 + n_props] @ frame.otb_star[..., 0]
        suite.fourier_top = FourierBaseline().fit(panel.dates, top, aggregate_events(panel.event, n_segs),
                                                  history, n)

        suite.nhits = DeepForecaster.fit("nhits", cfg["deep"], frame, fit_idx, seed, tag)
        suite.tft = DeepForecaster.fit("tft", cfg["deep"], frame, fit_idx, seed + 1, tag)
        suite.xgb = PaceXGBoost.fit(frame, fit_idx, cfg["xgboost"], seed, tag)
        suite.adr = MarginalADRModel.fit(frame, fit_idx, cfg["xgboost"], seed, tag)
        suite.lgbm = PaceLightGBM.fit(frame, fit_idx, cfg["xgboost"], seed, tag)
        suite._calibrate(frame, val_idx, s_mat)
        return suite

    def _calibrate(self, frame, val_idx, s_mat):
        panel = frame.panel
        n_s, n_v, n_l = panel.n_series, len(val_idx), len(self.eval_leads)
        s = np.repeat(np.arange(n_s), n_v)
        d = np.tile(val_idx, n_s)
        truth = frame.otb_star[s, d, 0]
        self.resid_q = {m: np.zeros((n_l, n_s, 2)) for m in POINT_MODELS}
        self.weights = np.zeros((n_l, len(ENSEMBLE_MEMBERS)))
        self.mint_w = np.zeros((n_l, len(s_mat), len(s_mat)))
        top_base = self.top_forecast(frame, val_idx)
        top_truth = s_mat[: len(top_base)] @ frame.otb_star[:, val_idx, 0]
        for j, lead in enumerate(self.eval_leads):
            t = np.full(len(s), lead)
            finals = {m: self.predict(m, frame, s, d, t, final_only=True)[:, 0, 1]
                      for m in POINT_MODELS + QUANTILE_MODELS}
            for m in POINT_MODELS:
                resid = (truth - finals[m]).reshape(n_s, n_v)
                self.resid_q[m][j] = np.quantile(resid, [QUANTILES[0], QUANTILES[2]], axis=1).T
            wmape = np.array([np.abs(finals[m] - truth).sum() / truth.sum() for m in ENSEMBLE_MEMBERS])
            inv = 1.0 / np.maximum(wmape, 1e-4) ** 2
            self.weights[j] = inv / inv.sum()
            bottom = sum(w * finals[m] for w, m in zip(self.weights[j], ENSEMBLE_MEMBERS)).reshape(n_s, n_v)
            bottom_resid = frame.otb_star[:, val_idx, 0] - bottom
            self.mint_w[j] = shrinkage_covariance(np.vstack([top_truth - top_base, bottom_resid]).T)

    # ----------------------------------------------------------------- inference
    def top_forecast(self, frame, date_idx) -> np.ndarray:
        """Independent portfolio and property base forecasts [1 + P, H] from the Fourier baseline."""
        panel = frame.panel
        n_segs = len(panel.segments)
        s_mat = summing_matrix(len(panel.properties), n_segs)
        top = s_mat[: 1 + len(panel.properties)] @ frame.otb_star[..., 0]
        events = aggregate_events(panel.event, n_segs)
        k = len(top)
        rows = np.repeat(np.arange(k), len(date_idx))
        pred = self.fourier_top.predict(panel.dates, top, events, rows, np.tile(date_idx, k), frame.n_history)
        return pred.reshape(k, len(date_idx))

    def predict(self, model: str, frame, s, d, t, final_only: bool = False) -> np.ndarray:
        """Rooms trajectory [n, L, 3] (q10, q50, q90) indexed by days-to-arrival."""
        s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
        if model == "nhits":
            return self.nhits.predict(frame, s, d, t)
        if model == "tft":
            return self.tft.predict(frame, s, d, t)
        if model == "xgboost":
            return self.xgb.predict(frame, s, d, t, targets=[0] if final_only else None)
        if model == "ensemble":
            idx = self.lead_index(t)
            return sum(self.weights[idx, k][:, None, None] * self.predict(m, frame, s, d, t, final_only)
                       for k, m in enumerate(ENSEMBLE_MEMBERS)).astype(np.float32)
        return self._point_with_interval(model, frame, s, d, t)

    def _point_with_interval(self, model, frame, s, d, t):
        panel = frame.panel
        if model in classical_pickup.METHODS:
            point = classical_pickup.predict(frame, s, d, t, model)
        elif model == "fourier":
            events = np.repeat(panel.event, len(panel.segments), axis=0)
            final = self.fourier.predict(panel.dates, frame.otb_star[..., 0], events, s, d, frame.n_history)
            point = baseline_trajectory(frame, final, s, d, t)
        elif model == "lightgbm":  # final-day model: comparable curve gives the intermediate shape
            point = baseline_trajectory(frame, self.lgbm.predict_final(frame, s, d, t), s, d, t)
        else:
            raise ValueError(f"Unknown model: {model}")
        offsets = self.resid_q.get(model)
        out = np.repeat(point[..., None], 3, axis=2)
        if offsets is None or not len(offsets):
            return out.astype(np.float32)
        q = offsets[self.lead_index(t), s]  # [n, 2]
        leads = np.arange(point.shape[1])[None, :]
        # Uncertainty grows with the share of the remaining horizon already travelled.
        grow = np.sqrt(np.clip((t[:, None] - leads) / np.maximum(t, 1)[:, None], 0, 1))
        out[..., 0] = np.maximum(point + np.minimum(q[:, :1], 0) * grow, 0)
        out[..., 2] = point + np.maximum(q[:, 1:], 0) * grow
        return out.astype(np.float32)

    # --------------------------------------------------------------- persistence
    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.nhits.save(directory / "nhits.pt")
        self.tft.save(directory / "tft.pt")
        self.xgb.save(directory / "xgb_pickup.json")
        self.adr.save(directory / "xgb_marginal_adr.json")
        self.lgbm.save(directory / "lightgbm_pickup.txt")
        arrays = {"em_mu": self.em.mu, "em_sigma": self.em.sigma, "em_fraction": self.em.fraction,
                  "fourier_coef": self.fourier.coef, "fourier_fill": self.fourier.fill,
                  "top_coef": self.fourier_top.coef, "top_fill": self.fourier_top.fill,
                  "weights": self.weights, "mint_w": self.mint_w,
                  **{f"resid_{m}": v for m, v in self.resid_q.items()}}
        np.savez_compressed(directory / "suite_state.npz", **arrays)
        meta = {"eval_leads": self.eval_leads, "em_iterations": self.em.iterations,
                "ridge": self.fourier.ridge, "lightgbm_device": self.lgbm.device,
                "ensemble_members": list(ENSEMBLE_MEMBERS)}
        (directory / "suite_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        import lightgbm as lgb

        meta = json.loads((directory / "suite_meta.json").read_text(encoding="utf-8"))
        suite = cls(meta["eval_leads"])
        with np.load(directory / "suite_state.npz") as z:
            suite.em = EMModel(z["em_mu"], z["em_sigma"], z["em_fraction"], meta["em_iterations"])
            suite.fourier = FourierBaseline.from_state(
                {"ridge": meta["ridge"], "coef": z["fourier_coef"], "fill": z["fourier_fill"]})
            suite.fourier_top = FourierBaseline.from_state(
                {"ridge": meta["ridge"], "coef": z["top_coef"], "fill": z["top_fill"]})
            suite.weights, suite.mint_w = z["weights"], z["mint_w"]
            suite.resid_q = {m: z[f"resid_{m}"] for m in POINT_MODELS}
        suite.nhits = DeepForecaster.load(directory / "nhits.pt")
        suite.tft = DeepForecaster.load(directory / "tft.pt")
        suite.xgb = PaceXGBoost.load(directory / "xgb_pickup.json")
        suite.adr = MarginalADRModel.load(directory / "xgb_marginal_adr.json")
        suite.lgbm = PaceLightGBM(lgb.Booster(model_file=str(directory / "lightgbm_pickup.txt")),
                                  meta["lightgbm_device"])
        return suite
