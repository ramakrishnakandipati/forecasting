"""Hierarchical Bayesian arrival, cancellation and ADR model (NumPyro).

Cells are (stay_date, segment, lead bucket); bucket 0 is the furthest lead.
Arrivals and cancellations are Negative Binomial with log-linear means; segment
intercepts and lead-time random walks are partially pooled (non-centred).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, AutoNormal

from src.data.generator import SEGMENTS, PaceData

N_SEG = len(SEGMENTS)
SITES = ("arr_eff", "can_eff", "dow_eff", "beta_event", "beta_ren", "beta_comp", "beta_otb",
         "date_eff", "alpha_arr", "alpha_can", "adr_seg", "adr_dow", "adr_event", "adr_ren",
         "adr_comp", "adr_lead", "sigma_adr")
HYPER_SITES = ("mu_base", "sigma_seg", "sigma_lt", "sigma_lt_dev", "sigma_date", "alpha_arr",
               "alpha_can", "beta_event", "beta_ren", "beta_otb")


@dataclass
class Buckets:
    """Lead-time buckets in booking order."""

    matrix: np.ndarray  # (T, B) one-hot: step belongs to bucket
    low: np.ndarray  # smallest lead per bucket
    high: np.ndarray  # largest lead per bucket

    @property
    def mid(self) -> np.ndarray:
        return (self.low + self.high) / 2.0

    def index_of_lead(self, lead: int) -> int:
        hit = np.where((self.low <= lead) & (lead <= self.high))[0]
        if not hit.size:
            raise ValueError(f"lead_time {lead} is outside the modelled range")
        return int(hit[0])


def make_buckets(edges: list[int], max_lead: int) -> Buckets:
    pairs = [(lo, min(hi - 1, max_lead)) for lo, hi in zip(edges[:-1], edges[1:]) if lo <= max_lead]
    pairs = pairs[::-1]
    lead = max_lead - np.arange(max_lead + 1)
    matrix = np.stack([(lead >= lo) & (lead <= hi) for lo, hi in pairs], axis=1).astype(np.float32)
    if not np.all(matrix.sum(1) == 1):
        raise ValueError("lead_edges must cover every lead from 0 to max_lead exactly once")
    return Buckets(matrix, np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))


def training_table(data: PaceData, buckets: Buckets, asof_index: int) -> dict[str, np.ndarray]:
    """Flat arrays of fully observed cells, plus the per (segment, bucket) OTB centring."""
    B = buckets.matrix.shape[1]
    mask = data.observed_mask(asof_index)
    width = buckets.matrix.sum(0)
    complete = (mask.astype(np.float32) @ buckets.matrix) == width  # (S, B)
    arr = data.arrivals @ buckets.matrix
    can = data.cancels @ buckets.matrix
    value = (data.arrivals * data.adr) @ buckets.matrix
    sold = (data.sold_out.astype(np.float32) @ buckets.matrix) > 0
    first_step = buckets.matrix.argmax(0)
    prior = np.concatenate([np.zeros_like(data.otb[:, :, :1]), data.otb[:, :, :-1]], axis=2)
    otb_prior = prior[:, :, first_step]  # (S, M, B)

    s, m, b = np.meshgrid(np.arange(data.n_dates), np.arange(N_SEG), np.arange(B), indexing="ij")
    keep = complete[s, b]
    s, m, b = s[keep], m[keep], b[keep]
    log_otb = np.log1p(otb_prior)
    centre = np.zeros((N_SEG, B), np.float32)
    for j in range(B):
        if complete[:, j].any():
            centre[:, j] = log_otb[complete[:, j], :, j].mean(axis=0)
    a = arr[s, m, b]
    return {
        "s": s, "m": m, "b": b, "dow": data.dow[s], "log_width": np.log(width[b]),
        "event": data.event[s], "ren": data.renovation[s], "comp": data.competitor[s],
        "otb_x": log_otb[s, m, b] - centre[m, b], "arrivals": a, "cancels": can[s, m, b],
        "exposure": width[b] * (otb_prior[s, m, b] + 0.5 * a), "uncensored": ~sold[s, m, b],
        "log_adr": np.log(np.where(a > 0, value[s, m, b] / np.maximum(a, 1), 1.0)),
        "lead_x": buckets.mid[b] / data.max_lead, "centre": centre,
    }


def hierarchical_model(d: dict[str, jax.Array], n_dates: int, n_buckets: int) -> None:
    mu_base = numpyro.sample("mu_base", dist.Normal(0.0, 2.0))
    sigma_seg = numpyro.sample("sigma_seg", dist.HalfNormal(1.0))
    sigma_lt = numpyro.sample("sigma_lt", dist.HalfNormal(0.6))
    sigma_lt_dev = numpyro.sample("sigma_lt_dev", dist.HalfNormal(0.4))
    z_seg = numpyro.sample("z_seg", dist.Normal(0, 1).expand([N_SEG]).to_event(1))
    z_lt = numpyro.sample("z_lt", dist.Normal(0, 1).expand([n_buckets]).to_event(1))
    z_dev = numpyro.sample("z_dev", dist.Normal(0, 1).expand([N_SEG, n_buckets]).to_event(2))
    walk = jnp.cumsum(sigma_lt * z_lt) + jnp.cumsum(sigma_lt_dev * z_dev, axis=1)
    walk = walk - walk.mean(axis=1, keepdims=True)
    arr_eff = numpyro.deterministic("arr_eff", mu_base + (sigma_seg * z_seg)[:, None] + walk)

    dow_raw = numpyro.sample("dow_raw", dist.Normal(0, 0.4).expand([N_SEG, 7]).to_event(2))
    dow_eff = numpyro.deterministic("dow_eff", dow_raw - dow_raw.mean(axis=1, keepdims=True))
    sigma_date = numpyro.sample("sigma_date", dist.HalfNormal(0.2))
    z_date = numpyro.sample("z_date", dist.Normal(0, 1).expand([n_dates]).to_event(1))
    date_eff = numpyro.deterministic("date_eff", sigma_date * z_date)
    beta_event = numpyro.sample("beta_event", dist.Normal(0, 0.5))
    beta_ren = numpyro.sample("beta_ren", dist.Normal(0, 0.5))
    beta_comp = numpyro.sample("beta_comp", dist.Normal(0, 0.2).expand([N_SEG]).to_event(1))
    beta_otb = numpyro.sample("beta_otb", dist.Normal(0, 0.2))

    c_base = numpyro.sample("c_base", dist.Normal(-6.0, 1.5))
    sigma_c_seg = numpyro.sample("sigma_c_seg", dist.HalfNormal(1.0))
    sigma_c_lt = numpyro.sample("sigma_c_lt", dist.HalfNormal(0.8))
    z_c_seg = numpyro.sample("z_c_seg", dist.Normal(0, 1).expand([N_SEG]).to_event(1))
    z_c = numpyro.sample("z_c", dist.Normal(0, 1).expand([N_SEG, n_buckets]).to_event(2))
    can_walk = jnp.cumsum(sigma_c_lt * z_c, axis=1)
    can_walk = can_walk - can_walk.mean(axis=1, keepdims=True)
    can_eff = numpyro.deterministic("can_eff", c_base + (sigma_c_seg * z_c_seg)[:, None] + can_walk)

    alpha_arr = numpyro.sample("alpha_arr", dist.LogNormal(1.5, 1.0))
    alpha_can = numpyro.sample("alpha_can", dist.LogNormal(1.5, 1.0))

    adr_seg = numpyro.sample("adr_seg", dist.Normal(5.2, 0.5).expand([N_SEG]).to_event(1))
    adr_dow = numpyro.sample("adr_dow", dist.Normal(0, 0.15).expand([7]).to_event(1))
    adr_event = numpyro.sample("adr_event", dist.Normal(0, 0.3))
    adr_ren = numpyro.sample("adr_ren", dist.Normal(0, 0.2))
    adr_comp = numpyro.sample("adr_comp", dist.Normal(0, 0.2))
    adr_lead = numpyro.sample("adr_lead", dist.Normal(0, 0.2))
    sigma_adr = numpyro.sample("sigma_adr", dist.HalfNormal(0.2))

    m, b, s = d["m"], d["b"], d["s"]
    log_mu_a = (d["log_width"] + arr_eff[m, b] + dow_eff[m, d["dow"]] + date_eff[s]
                + beta_event * d["event"] + beta_ren * d["ren"] + beta_comp[m] * d["comp"]
                + beta_otb * d["otb_x"])
    # Sold-out cells are censored demand, so they do not inform the arrival rate.
    with numpyro.handlers.mask(mask=d["uncensored"]):
        numpyro.sample("obs_arr", dist.NegativeBinomial2(
            jnp.exp(jnp.clip(log_mu_a, -12, 9)), alpha_arr), obs=d["arrivals"])
    has_exposure = d["exposure"] > 0
    mu_c = jnp.exp(jnp.clip(can_eff[m, b], -14, 0)) * jnp.where(has_exposure, d["exposure"], 1.0)
    with numpyro.handlers.mask(mask=has_exposure):
        numpyro.sample("obs_can", dist.NegativeBinomial2(mu_c, alpha_can), obs=d["cancels"])
    mean_adr = (adr_seg[m] + adr_dow[d["dow"]] + adr_event * d["event"] + adr_ren * d["ren"]
                + adr_comp * d["comp"] + adr_lead * d["lead_x"])
    scale = sigma_adr / jnp.sqrt(jnp.maximum(d["arrivals"], 1.0))
    with numpyro.handlers.mask(mask=d["arrivals"] > 0):
        numpyro.sample("obs_adr", dist.Normal(mean_adr, scale), obs=d["log_adr"])


@dataclass
class Posterior:
    samples: dict[str, np.ndarray]  # each (draws, ...)
    centre: np.ndarray
    diagnostics: dict[str, Any]


def fit_bayesian(data: PaceData, buckets: Buckets, cfg: dict[str, Any], mode: str = "svi",
                 asof_index: int | None = None, seed: int = 0) -> Posterior:
    """Fit by SVI or NUTS and return thinned posterior draws of the predictive sites."""
    asof = data.asof_index if asof_index is None else asof_index
    table = training_table(data, buckets, asof)
    centre = table.pop("centre")
    arrays = {k: jnp.asarray(v.astype(np.float32) if v.dtype == np.float64 else v)
              for k, v in table.items()}
    args = (arrays, data.n_dates, buckets.matrix.shape[1])
    draws = int(cfg["posterior_draws"])
    key = jax.random.PRNGKey(seed)
    diagnostics: dict[str, Any] = {"mode": mode, "n_cells": int(arrays["m"].size)}

    if mode == "svi":
        guide_cls = AutoLowRankMultivariateNormal if cfg["guide"] == "low_rank" else AutoNormal
        guide = guide_cls(hierarchical_model, init_loc_fn=numpyro.infer.init_to_median,
                          init_scale=0.05)
        svi = SVI(hierarchical_model, guide,
                  numpyro.optim.ClippedAdam(cfg["svi_lr"], clip_norm=10.0), Trace_ELBO())
        result = svi.run(key, int(cfg["svi_steps"]), *args, progress_bar=False)
        losses = np.array(result.losses)
        if not np.isfinite(losses[-1]):
            raise RuntimeError("SVI diverged: final loss is not finite")
        stride = max(len(losses) // 200, 1)
        diagnostics["loss_trace"] = [float(x) for x in losses[::stride]]
        predictive = numpyro.infer.Predictive(
            hierarchical_model, guide=guide, params=result.params, num_samples=draws,
            return_sites=list(set(SITES + HYPER_SITES)))
        raw = predictive(jax.random.fold_in(key, 1), *args)
        samples = {k: np.array(raw[k]) for k in SITES}
        diagnostics["parameters"] = {
            k: {"mean": float(np.mean(raw[k])), "sd": float(np.std(raw[k]))} for k in HYPER_SITES}
    elif mode == "nuts":
        kernel = NUTS(hierarchical_model, target_accept_prob=0.85, max_tree_depth=9,
                      init_strategy=numpyro.infer.init_to_median)
        mcmc = MCMC(kernel, num_warmup=int(cfg["nuts_warmup"]), num_samples=int(cfg["nuts_samples"]),
                    num_chains=int(cfg["nuts_chains"]), chain_method="vectorized", progress_bar=False)
        mcmc.run(key, *args)
        grouped = mcmc.get_samples(group_by_chain=True)
        flat = mcmc.get_samples()
        total = flat["mu_base"].shape[0]
        pick = np.linspace(0, total - 1, draws).astype(int)
        samples = {k: np.array(flat[k])[pick] for k in SITES}
        stats = summary({k: np.array(grouped[k]) for k in HYPER_SITES}, group_by_chain=True)
        diagnostics["parameters"] = {
            k: {"mean": float(np.mean(v["mean"])), "sd": float(np.mean(v["std"])),
                "r_hat": float(np.max(v["r_hat"])), "n_eff": float(np.min(v["n_eff"]))}
            for k, v in stats.items()}
        diagnostics["divergences"] = int(np.array(mcmc.get_extra_fields()["diverging"]).sum())
        diagnostics["max_r_hat"] = max(p["r_hat"] for p in diagnostics["parameters"].values())
        diagnostics["min_n_eff"] = min(p["n_eff"] for p in diagnostics["parameters"].values())
    else:
        raise ValueError("mode must be 'svi' or 'nuts'")
    return Posterior(samples=samples, centre=centre, diagnostics=diagnostics)


@jax.jit
def _predict(key, p, otb0, width, dow, event, ren, comp, centre, lead_x):
    """Simulate remaining buckets forward so OTB feeds the next bucket without leakage."""
    key_a, key_c, key_adr = jax.random.split(key, 3)
    log_rate = (p["arr_eff"][:, None, :, :]
                + jnp.moveaxis(p["dow_eff"][:, :, dow], 2, 1)[..., None]
                + (p["date_eff"] + p["beta_event"][:, None] * event
                   + p["beta_ren"][:, None] * ren)[:, :, None, None]
                + (p["beta_comp"][:, None, :] * comp[None, :, None])[..., None])  # (D,N,M,B)
    hazard = jnp.exp(jnp.clip(p["can_eff"], -14, 0))
    a_alpha = p["alpha_arr"][:, None, None]
    c_alpha = p["alpha_can"][:, None, None]

    def negbin(k, mean, alpha):
        k_gamma, k_poisson = jax.random.split(k)
        rate = jax.random.gamma(k_gamma, jnp.broadcast_to(alpha, mean.shape)) / alpha * mean
        return jax.random.poisson(k_poisson, rate).astype(jnp.float32)

    def body(on_books, inputs):
        b, k_a, k_c = inputs
        w = width[:, b][None, :, None]
        x = jnp.log1p(on_books) - centre[:, b]
        mu_a = jnp.exp(jnp.clip(log_rate[..., b] + p["beta_otb"][:, None, None] * x, -12, 6)) * w
        arr = jnp.where(w > 0, negbin(k_a, mu_a, a_alpha), 0.0)
        mu_c = hazard[:, None, :, b] * w * (on_books + 0.5 * arr)
        can = jnp.where(mu_c > 0, negbin(k_c, jnp.maximum(mu_c, 1e-6), c_alpha), 0.0)
        can = jnp.minimum(can, on_books + arr)
        return on_books + arr - can, (arr, can)

    n_b = width.shape[1]
    init = jnp.broadcast_to(otb0[None], log_rate.shape[:3])
    _, (arr, can) = jax.lax.scan(
        body, init, (jnp.arange(n_b), jax.random.split(key_a, n_b), jax.random.split(key_c, n_b)))
    arr, can = jnp.moveaxis(arr, 0, -1), jnp.moveaxis(can, 0, -1)
    mean_adr = (p["adr_seg"][:, None, :] + p["adr_dow"][:, dow][:, :, None]
                + (p["adr_event"][:, None] * event + p["adr_ren"][:, None] * ren
                   + p["adr_comp"][:, None] * comp)[:, :, None])[..., None] \
        + (p["adr_lead"][:, None] * lead_x[None, :])[:, None, None, :]
    # Noise shrinks with the number of rooms averaged into a cell ADR.
    noise = (jax.random.normal(key_adr, mean_adr.shape) * p["sigma_adr"][:, None, None, None]
             / jnp.sqrt(jnp.maximum(arr, 1.0)))
    return arr, can, jnp.exp(mean_adr + noise)


def predict(posterior: Posterior, data: PaceData, buckets: Buckets, rows: np.ndarray,
            asof_index: int | None = None, flags: dict[str, np.ndarray] | None = None,
            seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior predictive (arrivals, cancels, ADR), each (draws, N, M, B).

    `flags` overrides event / renovation / competitor for counterfactuals. Reusing
    `seed` across scenarios gives common random numbers.
    """
    flags = flags or {}
    future = ~data.observed_mask(asof_index)[rows]
    width = future.astype(np.float32) @ buckets.matrix
    p = {k: jnp.asarray(v) for k, v in posterior.samples.items()}
    p["date_eff"] = p["date_eff"][:, rows]
    arr, can, adr = _predict(
        jax.random.PRNGKey(seed), p, jnp.asarray(data.otb_at_asof(asof_index)[rows], jnp.float32),
        jnp.asarray(width), jnp.asarray(data.dow[rows]),
        jnp.asarray(flags.get("event", data.event[rows]), jnp.float32),
        jnp.asarray(flags.get("renovation", data.renovation[rows]), jnp.float32),
        jnp.asarray(flags.get("competitor", data.competitor[rows]), jnp.float32),
        jnp.asarray(posterior.centre), jnp.asarray(buckets.mid / data.max_lead, jnp.float32))
    return np.array(arr), np.array(can), np.array(adr)


def curve_diagnostics(posterior: Posterior, data: PaceData, buckets: Buckets) -> dict[str, Any]:
    """Per segment and bucket: unpooled daily rate vs the pooled posterior curve."""
    table = training_table(data, buckets, data.asof_index)
    width = buckets.matrix.sum(0)
    rate = np.exp(posterior.samples["arr_eff"])
    hazard = np.exp(posterior.samples["can_eff"])
    out: dict[str, Any] = {"lead_mid": buckets.mid.tolist(), "segments": {}}
    for i, name in enumerate(SEGMENTS):
        raw, nonzero = [], []
        for j in range(len(width)):
            sel = (table["m"] == i) & (table["b"] == j)
            raw.append(float(table["arrivals"][sel].mean() / width[j]) if sel.any() else 0.0)
            nonzero.append(float((table["arrivals"][sel] > 0).mean()) if sel.any() else 0.0)
        q = np.quantile(rate[:, i], [0.1, 0.5, 0.9], axis=0)
        out["segments"][name] = {
            "raw_rate": raw, "nonzero_share": nonzero, "p10": q[0].tolist(), "p50": q[1].tolist(),
            "p90": q[2].tolist(), "cancel_hazard_p50": np.median(hazard[:, i], axis=0).tolist()}
    return out
