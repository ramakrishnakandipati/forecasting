"""Unit and integration tests: device routing, data, Kalman, posterior, metrics and API."""

from __future__ import annotations

import copy
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.api.app import create_app
from src.data.generator import SEGMENTS, generate_pace_data
from src.models import dlm_kalman as kf
from src.models.bayesian_hmc import fit_bayesian, make_buckets, predict
from src.models.ensemble_reconcile import blend_draws, finalise, kalman_weight
from src.pipeline.orchestrator import ForecastingService
from src.utils import metrics
from src.utils.config import load_settings
from src.utils.hardware import hardware_status


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    s = load_settings()
    s["paths"]["artifacts"] = str(tmp_path_factory.mktemp("artifacts"))
    s["data"].update(n_stay_days=220, history_days=170, start_date="2026-03-01")
    s["data"]["competitor"]["start_day"] = 130
    s["data"]["events"]["start_days"] = [40, 120, 190]
    s["bayes"].update(svi_steps=600, posterior_draws=100, nuts_warmup=40, nuts_samples=40)
    s["backtest"].update(n_origins=1, horizon=20)
    return s


@pytest.fixture(scope="module")
def data(settings):
    return generate_pace_data(settings["data"])


@pytest.fixture(scope="module")
def buckets(settings):
    return make_buckets(settings["bayes"]["lead_edges"], 120)


# ---------------------------------------------------------------- hardware
def test_device_routing_matches_hardware():
    status = hardware_status()
    assert status["backend"] == jax.default_backend()
    assert status["gpu_available"] == (jax.default_backend() == "gpu")
    assert (status["device_name"] == "CPU") != status["gpu_available"]
    device = next(iter(jnp.ones(3).devices()))
    assert device.platform == ("gpu" if status["gpu_available"] else "cpu")


def test_cpu_fallback_in_a_fresh_process():
    code = ("from src.utils.hardware import hardware_status as h;"
            "s=h();assert s['backend']=='cpu' and not s['gpu_available']")
    import os
    import sys
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})


# ---------------------------------------------------------------- data
def test_data_shapes_and_consistency(data):
    assert data.arrivals.shape == (220, len(SEGMENTS), 121)
    net = np.cumsum(data.arrivals - data.cancels, axis=2)
    np.testing.assert_allclose(net, data.otb)
    assert data.otb.min() >= 0
    assert data.observed_mask()[0].all()
    assert not data.observed_mask()[-1].all()
    assert (data.capacity[data.renovation > 0] < data.capacity[data.renovation == 0].max()).all()
    frame = data.to_frame()
    assert (frame["booking_date"] <= data.asof_date).all()


def test_data_dynamics(data):
    """Events lift demand and Group is sparse."""
    total = data.arrivals.sum(axis=(1, 2))
    assert total[data.event > 0].mean() > 1.2 * total[data.event == 0].mean()
    zero = (data.arrivals == 0).mean(axis=(0, 2))
    assert zero[SEGMENTS.index("Group")] > zero[SEGMENTS.index("Transient_BAR")] + 0.2


def test_data_is_reproducible(settings, data):
    np.testing.assert_array_equal(generate_pace_data(settings["data"]).arrivals, data.arrivals)


# ---------------------------------------------------------------- Kalman
def _numpy_filter(y, observed, F, V, G, W, C0):
    m, C = np.zeros(4), C0.copy()
    for t in range(len(y)):
        a, R = G @ m, G @ C @ G.T + W
        if observed[t]:
            K = R @ F[t] / (F[t] @ R @ F[t] + V[t])
            m, C = a + K * (y[t] - F[t] @ a), R - np.outer(K, F[t] @ R)
        else:
            m, C = a, R
    return m, C


def test_kalman_matches_reference_and_stays_positive_definite(settings):
    rng = np.random.default_rng(0)
    G, W, F = kf.system_matrices(settings["kalman"], 121)
    y = rng.normal(0, 0.5, 121).astype(np.float32)
    observed = (rng.random(121) > 0.2).astype(np.float32)
    V = rng.uniform(0.1, 1.0, 121).astype(np.float32)
    m, C, a, R = kf.filter_series(y, observed, F, V, G, W, jnp.asarray(kf.C0))
    ref_m, ref_C = _numpy_filter(y, observed, F, V, G, W, kf.C0.astype(float))
    np.testing.assert_allclose(np.array(m[-1]), ref_m, atol=1e-4)
    np.testing.assert_allclose(np.array(C[-1]), ref_C, atol=1e-4)
    assert np.linalg.eigvalsh(np.array(C, dtype=float)).min() > 0
    smooth_m, smooth_C = kf.smooth_series(m, C, a, R, jnp.asarray(G))
    np.testing.assert_allclose(np.array(smooth_m[-1]), np.array(m[-1]))
    assert np.trace(np.array(smooth_C[50])) <= np.trace(np.array(C[50])) + 1e-6


def test_nightly_update_equals_batch_filtering(settings, data):
    """Stepping one night forward must equal refiltering with the same baseline."""
    asof = data.asof_index
    state = kf.fit_kalman(data, settings["kalman"], asof_index=asof - 1)
    S, M = data.n_dates, len(SEGMENTS)
    lead = np.arange(S) - asof
    open_rows = np.where((lead >= 0) & (lead <= 120))[0]
    steps = 120 - lead[open_rows]
    arrivals, cancels = np.zeros((S, M)), np.zeros((S, M))
    arrivals[open_rows] = data.arrivals[open_rows, :, steps]
    cancels[open_rows] = data.cancels[open_rows, :, steps]
    updated = kf.nightly_update(state, data, asof, arrivals, cancels, np.ones((S, M), bool))

    row, step = int(open_rows[10]), int(steps[10])
    mask = data.observed_mask(asof)[row].astype(np.float32)
    y = np.log1p(data.arrivals[row, 1]) - state.baseline[1, 0, data.dow[row]]
    m, C, _, _ = kf.filter_series(jnp.asarray(y, jnp.float32), jnp.asarray(mask), jnp.asarray(state.F),
                                  jnp.asarray(state.V[1, 0]), jnp.asarray(state.G),
                                  jnp.asarray(state.W), jnp.asarray(kf.C0))
    np.testing.assert_allclose(updated.m[row, 1, 0], np.array(m[step]), atol=1e-5)
    np.testing.assert_allclose(updated.C[row, 1, 0], np.array(C[step]), atol=1e-5)
    assert np.linalg.eigvalsh(updated.C.astype(float)).min() > 0
    with pytest.raises(ValueError):
        kf.nightly_update(updated, data, asof, arrivals, cancels, np.ones((S, M), bool))


# ---------------------------------------------------------------- Bayesian
def test_buckets_partition_leads(buckets):
    assert (buckets.matrix.sum(axis=1) == 1).all()
    assert buckets.low[-1] == 0 and buckets.high[0] == 120


def test_posterior_shapes_and_recovery(settings, data, buckets):
    cfg = {**settings["bayes"], "svi_steps": 1500}
    post = fit_bayesian(data, buckets, cfg, "svi")
    n_b = buckets.matrix.shape[1]
    assert post.samples["arr_eff"].shape == (100, len(SEGMENTS), n_b)
    assert post.samples["date_eff"].shape == (100, data.n_dates)
    # The generator multiplies demand by 1.5 during events and 0.78 during renovation.
    assert abs(post.samples["beta_event"].mean() - np.log(1.5)) < 0.2
    assert abs(post.samples["beta_ren"].mean() - np.log(0.78)) < 0.2

    rows = np.arange(data.asof_index + 1, data.asof_index + 11)
    arr, can, adr = predict(post, data, buckets, rows)
    assert arr.shape == can.shape == adr.shape == (100, 10, len(SEGMENTS), n_b)
    assert arr.min() >= 0 and can.min() >= 0 and adr.min() > 0
    on_books = data.otb_at_asof()[rows][None] + np.cumsum(arr - can, axis=-1).transpose(3, 0, 1, 2)
    assert on_books.min() >= -1e-3
    # Buckets that are fully in the past cannot receive new bookings.
    observed = data.observed_mask()[rows].astype(float) @ buckets.matrix
    done = observed == buckets.matrix.sum(0)
    assert arr.sum(axis=(0, 2))[done].sum() == 0


def test_nuts_runs_and_reports_diagnostics(settings, data, buckets):
    post = fit_bayesian(data, buckets, settings["bayes"], "nuts")
    assert post.samples["alpha_arr"].shape == (100,)
    assert {"divergences", "max_r_hat", "min_n_eff"} <= set(post.diagnostics)


# ---------------------------------------------------------------- blending and metrics
def test_blending_and_totals():
    rng = np.random.default_rng(1)
    bayes, kalman = rng.poisson(5, (200, 3, 2, 4)), rng.poisson(9, (200, 3, 2, 4))
    np.testing.assert_allclose(blend_draws(kalman, bayes, np.zeros(4)), bayes)
    np.testing.assert_allclose(np.sort(blend_draws(kalman, bayes, np.ones(4)), 0), np.sort(kalman, 0))
    weight = kalman_weight(np.array([0.0, 14.5, 100.0]), 14, 3)
    assert weight[0] > 0.98 and abs(weight[1] - 0.5) < 1e-9 and weight[2] < 0.01
    out = finalise(np.array([[10.0]]), np.array([[100.0]]), np.full((1, 1, 1, 1), 10.0),
                   np.full((1, 1, 1, 1), 4.0), np.full((1, 1, 1, 1), 200.0))
    assert out["rooms"].item() == 16 and out["adr"].item() == 150 and out["revenue"].item() == 2400


def test_metrics_against_hand_values():
    assert metrics.mae([1, 2, 3], [1, 3, 5]) == pytest.approx(1.0)
    assert metrics.wape([10, 20], [12, 17]) == pytest.approx(5 / 30)
    assert metrics.pinball_loss([10], [8], 0.9) == pytest.approx(1.8)
    assert metrics.pinball_loss([10], [12], 0.9) == pytest.approx(0.2)
    # Ensemble {0, 2}, observation 1: E|X-y| = 1, E|X-X'| = 1, CRPS = 0.5.
    assert metrics.crps_ensemble(np.array([[0.0], [2.0]]), np.array([1.0])) == pytest.approx(0.5)
    assert metrics.interval_coverage([1, 5], [0, 0], [2, 2]) == 0.5


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(settings):
    service = ForecastingService(copy.deepcopy(settings))
    return create_app(service).test_client()


def test_api_requires_data_then_model(client):
    assert client.get("/api/health").get_json()["data_ready"] is False
    assert client.post("/api/train", json={}).status_code == 409
    assert client.post("/api/forecast", json={}).status_code == 409
    assert client.post("/api/data/generate", json={"nope": 1}).status_code == 400
    assert client.post("/api/data/generate", data="{bad", content_type="application/json").status_code == 400


def test_api_end_to_end(client, settings):
    response = client.post("/api/data/generate", json={"capacity": 300})
    assert response.status_code == 200, response.get_json()
    assert client.post("/api/forecast", json={}).status_code == 409
    assert client.get("/api/data/summary?segment=OTA").status_code == 200

    response = client.post("/api/train", json={"mode": "svi"})
    assert response.status_code == 200, response.get_json()
    scores = response.get_json()["metrics"]
    assert {"crps", "wape", "pinball_p90", "coverage_90"} <= set(scores["segment_date"])
    # Loose accuracy floor on a short, lightly trained model.
    assert scores["property_date"]["wape"] < 0.25
    assert client.get("/api/health").get_json()["model_ready"] is True
    assert client.get("/api/model/diagnostics").status_code == 200

    forecast = client.post("/api/forecast", json={"group_size": 20}).get_json()
    assert len(forecast["records"]) == 30 * len(SEGMENTS)
    for record in forecast["records"] + forecast["property"]:
        q = record["room_nights"]
        assert q["p10"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p80"] <= q["p90"]
        assert q["p10"] >= 0
    first = forecast["property"][0]
    parts = [r["room_nights"]["mean"] for r in forecast["records"]
             if r["stay_date"] == first["stay_date"]]
    assert sum(parts) == pytest.approx(first["room_nights"]["mean"], abs=0.1)
    assert "minimum_group_adr" in first["displacement"]

    one = client.post("/api/forecast", json={"segment": "OTA", "lead_time": 3}).get_json()
    assert one["lead_bucket"] == {"lead_low": 3, "lead_high": 4}
    assert {r["segment"] for r in one["records"]} == {"OTA"}
    assert client.post("/api/forecast", json={"segment": "Nope"}).status_code == 400
    assert client.post("/api/forecast", json={"lead_time": 999}).status_code == 400
    assert client.post("/api/forecast", json={"start_date": "bad"}).status_code == 400

    as_of = client.get("/api/health").get_json()["as_of_date"]
    assert client.post("/api/kalman/nightly-update",
                       json={"snapshot_date": as_of}).status_code == 409
    update = client.post("/api/kalman/nightly-update", json={"shock_multiplier": 4}).get_json()
    assert np.sum(update["after_mean"]) > np.sum(update["before_mean"])
    assert client.get("/api/health").get_json()["as_of_date"] == update["snapshot_date"]
    mover = update["top_movers"][0]
    assert client.get("/api/kalman/trace", query_string={
        "stay_date": mover["stay_date"], "segment": mover["segment"]}).status_code == 200
    quiet = client.post("/api/kalman/nightly-update", json={"records": []})
    assert quiet.status_code == 200

    start = update["stay_dates"][10]
    scenario = client.post("/api/simulate-break", json={
        "break_type": "citywide_event", "start_date": start, "duration_days": 5}).get_json()
    assert scenario["impact"]["room_nights"]["p50"] > 0
    renovation = client.post("/api/simulate-break", json={
        "break_type": "renovation", "start_date": start, "duration_days": 10}).get_json()
    assert renovation["impact"]["room_nights"]["p50"] < 0
    assert client.post("/api/simulate-break", json={"break_type": "x", "start_date": start}).status_code == 400
    flow = client.get("/api/flow").get_json()
    assert set(flow["examples"]) == {"A", "B"}
    for example in flow["examples"].values():
        assert example["origin_date"] < example["stay_date"] <= update["snapshot_date"]
        assert example["reconcile"]["coherence_gap"] < 1e-3
        data_stage = example["data"]
        assert (data_stage["on_books_at_origin"] + data_stage["pickup_to_come"]
                == pytest.approx(data_stage["final_rooms"]))
        actual = sum(r["actual"] for r in example["blend"]["segments"])
        assert actual == pytest.approx(data_stage["final_rooms"])
    assert client.get("/apidocs/").status_code == 200
    assert "/api/forecast" in client.get("/apispec_1.json").get_json()["paths"]


def test_api_async_job_and_artifact_reload(client, settings):
    response = client.post("/api/train", json={"mode": "nuts", "backtest": False})
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]
    deadline = time.time() + 1500  # NUTS on CPU is slow and its run time varies
    while time.time() < deadline:
        job = client.get(f"/api/train/{job_id}").get_json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert job["status"] == "completed", job
    assert client.get("/api/train/unknown").status_code == 404
    reloaded = ForecastingService(copy.deepcopy(settings))
    assert reloaded.status()["model_ready"] and reloaded.status()["model"]["mode"] == "nuts"
