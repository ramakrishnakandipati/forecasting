"""Batched Dynamic Linear Model: Kalman filter, RTS smoother and nightly update (JAX).

One series per (stay_date, segment, channel), channel 0 = arrivals and 1 = cancellations,
filtered forward in booking time. The observation is log1p(daily count) minus a baseline
pooled by (segment, day of week, step). State = [level, trend, lead velocity, dow effect].
Forecasts are made in count space as pooled_mean_count * exp(F' theta) with gamma-Poisson
noise, which avoids the upward bias of back-transforming Gaussian noise on sparse counts:

    y_t = F_t' theta_t + v_t,   theta_t = G theta_{t-1} + w_t

Within one stay date the day-of-week effect cannot be separated from the level, so it
carries a tight prior and the pooled baseline holds most of the weekday pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from src.data.generator import PaceData

STATE_DIM = 4
C0 = np.diag([0.04, 0.0001, 0.04, 0.005]).astype(np.float32)


@dataclass
class KalmanState:
    """Fitted filter. Leading shape of m and C is (stay_date, segment, channel)."""

    m: np.ndarray
    C: np.ndarray
    baseline: np.ndarray  # (segment, channel, dow, step)
    V: np.ndarray  # (segment, channel, step)
    G: np.ndarray
    W: np.ndarray
    F: np.ndarray  # (step, state)
    base_mean: np.ndarray  # pooled mean count, (segment, channel, dow, step)
    alpha: np.ndarray  # count dispersion, (segment, channel)
    asof_index: int


def system_matrices(cfg: dict[str, Any], n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    G = np.eye(STATE_DIM, dtype=np.float32)
    G[0, 1], G[1, 1] = 1.0, cfg["phi"]
    W = np.diag([cfg["q_level"], cfg["q_trend"], cfg["q_velocity"], 1e-6]).astype(np.float32)
    F = np.zeros((n_steps, STATE_DIM), np.float32)
    F[:, 0], F[:, 3] = 1.0, 1.0
    F[:, 2] = np.arange(n_steps) / max(n_steps - 1, 1)
    return G, W, F


def kalman_step(m: jax.Array, C: jax.Array, y: jax.Array, observed: jax.Array, F: jax.Array,
                V: jax.Array, G: jax.Array, W: jax.Array) -> tuple[jax.Array, ...]:
    """Predict then Joseph-form update. A missing observation leaves the prediction."""
    a = G @ m
    R = G @ C @ G.T + W
    Q = F @ R @ F + V
    K = (R @ F / Q) * observed
    m_new = a + K * (y - F @ a)
    A = jnp.eye(m.shape[0]) - jnp.outer(K, F)
    C_new = A @ R @ A.T + jnp.outer(K, K) * V
    return m_new, 0.5 * (C_new + C_new.T), a, R


@jax.jit
def filter_series(y: jax.Array, observed: jax.Array, F: jax.Array, V: jax.Array,
                  G: jax.Array, W: jax.Array, prior_cov: jax.Array) -> tuple[jax.Array, ...]:
    """Filter one series. Returns filtered (m, C) and predicted (a, R) for every step."""

    def body(carry, inputs):
        m, C = carry
        y_t, obs_t, F_t, V_t = inputs
        m, C, a, R = kalman_step(m, C, y_t, obs_t, F_t, V_t, G, W)
        return (m, C), (m, C, a, R)

    init = (jnp.zeros(F.shape[1]), prior_cov)
    return jax.lax.scan(body, init, (y, observed, F, V))[1]


@jax.jit
def smooth_series(m: jax.Array, C: jax.Array, a: jax.Array, R: jax.Array,
                  G: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Rauch-Tung-Striebel smoother over the output of `filter_series`."""

    def body(carry, inputs):
        m_next, C_next = carry
        m_t, C_t, a_next, R_next = inputs
        J = jnp.linalg.solve(R_next, G @ C_t).T
        ms = m_t + J @ (m_next - a_next)
        Cs = C_t + J @ (C_next - R_next) @ J.T
        Cs = 0.5 * (Cs + Cs.T)
        return (ms, Cs), (ms, Cs)

    _, (ms, Cs) = jax.lax.scan(body, (m[-1], C[-1]), (m[:-1], C[:-1], a[1:], R[1:]), reverse=True)
    return jnp.concatenate([ms, m[-1:]]), jnp.concatenate([Cs, C[-1:]])


_batched_filter = jax.vmap(filter_series, in_axes=(0, 0, None, 0, None, None, None))
_batched_step = jax.jit(jax.vmap(kalman_step, in_axes=(0, 0, 0, 0, 0, 0, None, None)))


def observations(data: PaceData) -> np.ndarray:
    """(S, M, channel, T) log1p counts."""
    return np.log1p(np.stack([data.arrivals, data.cancels], axis=2)).astype(np.float32)


def fit_kalman(data: PaceData, cfg: dict[str, Any], asof_index: int | None = None) -> KalmanState:
    """Estimate the pooled baseline and noise, then filter every series up to the as-of date."""
    asof = data.asof_index if asof_index is None else asof_index
    y = observations(data)
    mask = data.observed_mask(asof)  # (S, T)
    S, M, Ch, T = y.shape

    weight = mask[:, None, None, :].astype(np.float32)
    counts = np.expm1(y)

    def pool(values: np.ndarray) -> np.ndarray:
        """(segment, channel, dow, step) means over observed cells, falling back to all days."""
        overall = (values * weight).sum(0) / np.maximum(weight.sum(0), 1)
        out = np.zeros((M, Ch, 7, T), np.float32)
        for d in range(7):
            sel = data.dow == d
            n = weight[sel].sum(0)
            mean = (values[sel] * weight[sel]).sum(0) / np.maximum(n, 1)
            out[:, :, d] = np.where(n > 0, mean, overall)
        return out

    def by_date(table: np.ndarray) -> np.ndarray:
        return np.moveaxis(table[:, :, data.dow], 2, 0)

    baseline, base_mean = pool(y), pool(counts)
    resid = y - by_date(baseline)
    empirical = (resid**2 * weight).sum(0) / np.maximum(weight.sum(0), 1)
    # A near-empty cell carries little information: floor V at Poisson noise in log space.
    typical = (by_date(base_mean) * weight).sum(0) / np.maximum(weight.sum(0), 1)
    V = np.maximum(empirical, 1.0 / (typical + 0.5)).astype(np.float32)
    mu = by_date(base_mean)
    excess = (((counts - mu) ** 2 - mu) * weight).sum(axis=(0, 3))
    alpha = np.clip((mu**2 * weight).sum(axis=(0, 3)) / np.maximum(excess, 1e-6), 0.5, 100.0)
    G, W, F = system_matrices(cfg, T)

    obs = np.broadcast_to(mask[:, None, None, :], y.shape).astype(np.float32)
    flat = (S * M * Ch, T)
    V_flat = np.broadcast_to(V[None], y.shape).reshape(flat)
    m, C, _, _ = _batched_filter(
        jnp.asarray(resid.reshape(flat), jnp.float32), jnp.asarray(obs.reshape(flat)), jnp.asarray(F),
        jnp.asarray(V_flat), jnp.asarray(G), jnp.asarray(W), jnp.asarray(C0))

    # Keep the posterior at each series' last observed step (the prior if not yet open).
    last = np.repeat(data.last_step(asof), M * Ch)
    idx = np.maximum(last, 0)
    rows = np.arange(len(last))
    m_last = np.array(m[rows, idx])
    C_last = np.array(C[rows, idx])
    m_last[last < 0], C_last[last < 0] = 0.0, C0
    return KalmanState(m=m_last.reshape(S, M, Ch, STATE_DIM),
                       C=C_last.reshape(S, M, Ch, STATE_DIM, STATE_DIM),
                       baseline=baseline, V=V, G=G, W=W, F=F,
                       base_mean=base_mean, alpha=alpha.astype(np.float32), asof_index=asof)


def nightly_update(state: KalmanState, data: PaceData, new_asof: int, arrivals: np.ndarray,
                   cancels: np.ndarray, present: np.ndarray) -> KalmanState:
    """Ingest the booking snapshot of day `new_asof` without refitting.

    `arrivals`, `cancels`, `present` are (S, M); only stay dates open on that day are used.
    The batch keeps a fixed (S, M, channel) shape so the step compiles once.
    """
    if new_asof != state.asof_index + 1:
        raise ValueError(f"expected snapshot index {state.asof_index + 1}, got {new_asof}")
    lead = np.arange(data.n_dates) - new_asof
    is_open = (lead >= 0) & (lead <= data.max_lead)
    steps = np.clip(data.max_lead - lead, 0, data.max_lead)
    S, M, Ch = state.m.shape[:3]

    y = np.log1p(np.stack([arrivals, cancels], axis=2))
    base = state.baseline[np.arange(M)[None, :, None], np.arange(Ch)[None, None, :],
                          data.dow[:, None, None], steps[:, None, None]]
    V = state.V[:, :, steps].transpose(2, 0, 1)
    observed = np.repeat((present & is_open[:, None])[:, :, None], Ch, axis=2)
    F = np.broadcast_to(state.F[steps][:, None, None, :], (S, M, Ch, STATE_DIM))
    size = S * M * Ch
    m_new, C_new, _, _ = _batched_step(
        jnp.asarray(state.m.reshape(size, STATE_DIM)),
        jnp.asarray(state.C.reshape(size, STATE_DIM, STATE_DIM)),
        jnp.asarray((y - base).reshape(size), jnp.float32),
        jnp.asarray(observed.reshape(size), jnp.float32),
        jnp.asarray(F.reshape(size, STATE_DIM)), jnp.asarray(V.reshape(size), jnp.float32),
        jnp.asarray(state.G), jnp.asarray(state.W))
    m, C = state.m.copy(), state.C.copy()
    m[is_open] = np.array(m_new).reshape(S, M, Ch, STATE_DIM)[is_open]
    C[is_open] = np.array(C_new).reshape(S, M, Ch, STATE_DIM, STATE_DIM)[is_open]
    return replace(state, m=m, C=C, asof_index=new_asof)


@partial(jax.jit, static_argnames=("draws",))
def _simulate(key, m, C, mean, alpha, last, F, G, W, draws: int):
    """Sample future count paths. m: (K, 4); mean: (K, T); returns (draws, K, T)."""
    k0, k1, k2, k3 = jax.random.split(key, 4)
    chol = jnp.linalg.cholesky(C + 1e-7 * jnp.eye(STATE_DIM))
    theta0 = m + jnp.einsum("kij,dkj->dki", chol, jax.random.normal(k0, (draws,) + m.shape))
    w_sd = jnp.sqrt(jnp.diag(W))

    def body(theta, inputs):
        t, key_w, key_g, key_p = inputs
        future = (t > last)[None, :]
        proposal = theta @ G.T + w_sd * jax.random.normal(key_w, theta.shape)
        theta = jnp.where(future[..., None], proposal, theta)
        mu = mean[:, t] * jnp.exp(jnp.clip(theta @ F[t], -4.0, 2.0))
        rate = jax.random.gamma(key_g, jnp.broadcast_to(alpha, mu.shape)) / alpha * mu
        count = jax.random.poisson(key_p, rate).astype(jnp.float32)
        return theta, jnp.where(future, count, 0.0)

    T = F.shape[0]
    inputs = (jnp.arange(T), jax.random.split(k1, T), jax.random.split(k2, T),
              jax.random.split(k3, T))
    _, counts = jax.lax.scan(body, theta0, inputs)
    return jnp.moveaxis(counts, 0, -1)


def sample_future_counts(state: KalmanState, data: PaceData, rows: np.ndarray,
                         draws: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Predictive arrivals and cancels for unobserved steps: two (draws, N, M, T) arrays."""
    N, M = rows.size, state.m.shape[1]
    Ch, T = 2, data.n_steps
    mean = np.moveaxis(state.base_mean[:, :, data.dow[rows]], 2, 0).reshape(N * M * Ch, T)
    alpha = np.broadcast_to(state.alpha[None], (N, M, Ch)).reshape(-1)
    last = np.repeat(data.last_step(state.asof_index)[rows], M * Ch)
    counts = _simulate(
        jax.random.PRNGKey(seed), jnp.asarray(state.m[rows].reshape(-1, STATE_DIM)),
        jnp.asarray(state.C[rows].reshape(-1, STATE_DIM, STATE_DIM)), jnp.asarray(mean),
        jnp.asarray(alpha, jnp.float32), jnp.asarray(last), jnp.asarray(state.F),
        jnp.asarray(state.G), jnp.asarray(state.W), draws=draws)
    out = np.array(counts).reshape(draws, N, M, Ch, T)
    return out[:, :, :, 0], out[:, :, :, 1]


def expected_remaining(state: KalmanState, data: PaceData,
                       rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form mean and approximate variance of remaining net pickup, each (N, M).

    Uses log-normal moments of the state per step and ignores covariance between steps.
    """
    last = data.last_step(state.asof_index)[rows]
    a = state.m[rows].astype(np.float64)  # (N, M, Ch, 4)
    R = state.C[rows].astype(np.float64)
    G, W, F = state.G.astype(np.float64), state.W.astype(np.float64), state.F.astype(np.float64)
    base = np.moveaxis(state.base_mean[:, :, data.dow[rows]], 2, 0)
    mean, var = np.zeros(a.shape[:3]), np.zeros(a.shape[:3])
    for t in range(data.n_steps):
        future = (t > last)[:, None, None]
        if not future.any():
            continue
        a = np.where(future[..., None], a @ G.T, a)
        R = np.where(future[..., None, None], G @ R @ G.T + W, R)
        q = np.minimum(np.einsum("i,nmcij,j->nmc", F[t], R, F[t]), 1.0)
        mu = base[..., t] * np.exp(np.clip(a @ F[t], -4.0, 2.0) + q / 2)
        mean += np.where(future, mu, 0)
        var += np.where(future, mu + mu**2 / state.alpha + mu**2 * (np.exp(q) - 1), 0)
    return mean[:, :, 0] - mean[:, :, 1], var[:, :, 0] + var[:, :, 1]
