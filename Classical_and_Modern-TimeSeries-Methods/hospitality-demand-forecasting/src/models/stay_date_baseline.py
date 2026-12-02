"""Harmonic ridge regression on stay-date final demand, solved in batch on the GPU."""
import numpy as np
import torch

from src.utils.gpu_utils import get_device

K_WEEK, K_YEAR = 3, 6


def design_matrix(dates, event_row, series_row, target_idx, n_history, fill) -> np.ndarray:
    """Columns: intercept, trend, weekly and yearly Fourier terms, event, DOW-aligned lag-364."""
    days = dates[target_idx].astype("int64")
    cols = [np.ones(len(target_idx)), (days - dates[0].astype("int64")) / 365.0]
    for k in range(1, K_WEEK + 1):
        cols += [np.sin(2 * np.pi * k * days / 7), np.cos(2 * np.pi * k * days / 7)]
    for k in range(1, K_YEAR + 1):
        cols += [np.sin(2 * np.pi * k * days / 365.25), np.cos(2 * np.pi * k * days / 365.25)]
    lag = target_idx - 364
    has = (lag >= 0) & (lag < n_history)
    lag_value = np.where(has, series_row[np.where(has, lag, 0)], fill)
    cols += [event_row[target_idx], lag_value / max(fill, 1.0), has.astype(float)]
    return np.column_stack(cols)


class FourierBaseline:
    """One ridge model per series. `series` and `events` are [N, D]."""

    def __init__(self, ridge: float = 3.0):
        self.ridge = ridge
        self.coef = None
        self.fill = None

    def fit(self, dates, series, events, train_idx, n_history):
        device = get_device()
        self.fill = series[:, train_idx].mean(axis=1)
        x = np.stack([design_matrix(dates, events[i], series[i], train_idx, n_history, self.fill[i])
                      for i in range(len(series))])
        x_t = torch.as_tensor(x, dtype=torch.float64, device=device)
        y_t = torch.as_tensor(series[:, train_idx], dtype=torch.float64, device=device).unsqueeze(-1)
        penalty = torch.eye(x_t.shape[2], dtype=torch.float64, device=device) * self.ridge
        penalty[0, 0] = 1e-8  # do not shrink the intercept
        gram = x_t.transpose(1, 2) @ x_t + penalty
        self.coef = torch.linalg.solve(gram, x_t.transpose(1, 2) @ y_t).squeeze(-1).cpu().numpy()
        return self

    def predict(self, dates, series, events, s, d, n_history) -> np.ndarray:
        s, d = np.asarray(s), np.asarray(d)
        out = np.zeros(len(s))
        for i in np.unique(s):
            m = s == i
            x = design_matrix(dates, events[i], series[i], d[m], n_history, self.fill[i])
            out[m] = x @ self.coef[i]
        return np.maximum(out, 0.0).astype(np.float32)

    def state(self) -> dict:
        return {"ridge": self.ridge, "coef": self.coef, "fill": self.fill}

    @classmethod
    def from_state(cls, state):
        obj = cls(state["ridge"])
        obj.coef, obj.fill = state["coef"], state["fill"]
        return obj


def baseline_trajectory(frame, final, s, d, t) -> np.ndarray:
    """Spread the stay-date forecast over remaining leads using the comparable pickup shape."""
    s, d, t = np.asarray(s), np.asarray(d), np.asarray(t)
    observed = frame.panel.otb[s, d]
    comp = frame.comp_curve(s, d, t)
    rows = np.arange(len(t))
    comp_now, comp_end = comp[rows, t], comp[:, 0]
    span = comp_end - comp_now
    progress = np.clip((comp - comp_now[:, None]) / np.where(np.abs(span) > 0.5, span, 1.0)[:, None], 0, 1)
    progress[:, 0] = 1.0
    otb_now = observed[rows, t]
    future = otb_now[:, None] + (final - otb_now)[:, None] * progress
    leads = np.arange(observed.shape[1])[None, :]
    return np.where(leads < t[:, None], np.maximum(future, 0), observed).astype(np.float32)
