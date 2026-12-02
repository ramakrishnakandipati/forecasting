"""Capacity censoring, EM recovery, feature leakage and the REST API."""
import numpy as np
import pytest

from api.app import create_app
from src.data.simulator import simulate
from src.data.unconstraining import em_censored_normal, unconstrain
from src.features.engineering import Store, build_features
from src.reconciliation import hierarchy as H


@pytest.fixture(scope="module")
def panel():
    return simulate(n_days=1200)


def test_capacity_censoring(panel):
    sold = panel.booked.sum(axis=(1, 2))
    assert sold.max() <= panel.capacity + 1e-6
    full = panel.sellout_lead >= 0
    assert 0.05 < full.mean() < 0.6
    np.testing.assert_allclose(sold[full], panel.capacity)
    np.testing.assert_allclose(panel.booked[~full], panel.demand[~full])


def test_em_recovers_censored_mean():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 20, (1, 5000))
    limit = 110.0
    mu, sigma, _ = em_censored_normal(np.minimum(y, limit), y > limit, np.ones_like(y, dtype=bool))
    assert abs(mu[0] - 100) < 1.5 and abs(sigma[0] - 20) < 1.5


def test_unconstraining_moves_towards_truth(panel):
    restated = unconstrain(panel)
    n = panel.n_hist
    changed = np.abs(restated.booked - panel.booked[:n]).sum(axis=(1, 2)) > 0
    truth = panel.demand[:n][changed].sum(axis=(1, 2))
    before = np.abs(panel.booked[:n][changed].sum(axis=(1, 2)) - truth).mean()
    after = np.abs(restated.booked[changed].sum(axis=(1, 2)) - truth).mean()
    assert after < before


def test_features_ignore_the_future(panel):
    """Rewriting every booking made after the origin must not change any feature."""
    origin, horizons = 800, np.array([1, 7, 30, 120])
    origins = np.full_like(horizons, origin)
    store = Store.build(panel, unconstrain(panel, fit_end=origin))
    before = build_features(store, origins, horizons)
    future = np.arange(len(panel.dates))[:, None] - np.arange(store.obs.shape[2])[None, :] > origin
    for cube in (store.obs, store.obs_rev, store.unc, store.unc_rev):
        daily = cube - np.concatenate([cube[..., 1:], np.zeros_like(cube[..., :1])], axis=-1)
        daily += 1000.0 * future[:len(cube), None, :]
        cube[...] = np.cumsum(daily[..., ::-1], axis=-1)[..., ::-1]
    np.testing.assert_allclose(build_features(store, origins, horizons), before, rtol=1e-5, atol=1e-5)


@pytest.fixture(scope="module")
def client(trained):
    path, _ = trained
    return create_app(path).test_client()


def test_health_and_docs(client):
    body = client.get("/api/v1/health").get_json()
    assert body["artifacts_ready"] and "cuda_available" in body["gpu"]
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").get_json()
    assert "/api/v1/simulate-scenario" in spec["paths"]


@pytest.mark.parametrize("method", ["mint", "bottom_up", "top_down"])
def test_forecast_is_coherent(client, method):
    body = client.post("/api/v1/forecast", json={"method": method}).get_json()
    assert body["audit"]["reconciled"]["coherent"]
    assert len(body["records"]) == 30 * H.N_NODES
    for r in body["records"]:
        assert abs(r["revenue"] - r["room_nights"] * r["adr"]) < 1e-6
        assert r["room_nights"] >= r["on_books"] - 1e-6


def test_scenario_propagates(client):
    payload = {"shocks": [{"segment": "Group", "bucket": "0-7d", "demand_pct": 25}]}
    body = client.post("/api/v1/simulate-scenario", json=payload).get_json()
    nodes = {n["node"]: n for n in body["nodes"]}
    assert body["audit"]["coherent"]
    assert nodes["Group|0-7d"]["room_nights_delta"] > 0
    assert nodes["Total_Property"]["room_nights_delta"] > 0
    segments = sum(nodes[s]["room_nights_delta"] for s in ["Transient", "Corporate", "Group", "OTA"])
    assert abs(segments - nodes["Total_Property"]["room_nights_delta"]) < 1e-6


def test_reconcile_endpoint(client):
    base = {name: 10.0 for name in H.NODE_NAMES}
    body = client.post("/api/v1/reconcile", json={"base": base}).get_json()
    assert body["max_coherence_error"] < 1e-9


def test_flow_examples(client):
    body = client.get("/api/v1/flow").get_json()
    examples = body["examples"]
    assert len(examples) == 2 and examples[0]["stay_date"] != examples[1]["stay_date"]
    for ex in examples:
        assert ex["horizon"] == {"A": 7, "B": 45}[ex["key"]]
        methods = {m["method"]: m for m in ex["methods"]}
        assert all(methods[m]["coherent"] for m in ("mint", "bottom_up", "top_down"))
        assert ex["data"]["booked"] <= ex["data"]["capacity"] + 1e-6
        assert abs(ex["data"]["true_demand"] - ex["actual"]["property_rn"]) < 1e-6
    assert {r["method"] for r in body["overall"]["operations"]} == {"base", "mint", "bottom_up", "top_down"}


def test_metrics(client):
    body = client.get("/api/v1/metrics").get_json()
    assert {r["method"] for r in body["levels"]} == {"base", "mint", "bottom_up", "top_down"}


@pytest.mark.parametrize("path,payload", [
    ("forecast", {"method": "magic"}),
    ("forecast", {"start_date": "yesterday"}),
    ("forecast", {"start_date": "2000-01-01"}),
    ("forecast", {"surprise": 1}),
    ("train", {"n_days": 10}),
    ("train", {"use_gpu": "yes"}),
    ("simulate-scenario", {"shocks": []}),
    ("simulate-scenario", {"shocks": [{"segment": "Nobody"}]}),
    ("simulate-scenario", {"shocks": [{"demand_pct": "lots"}]}),
    ("reconcile", {"base": {"Total_Property": 1}}),
])
def test_validation(client, path, payload):
    response = client.post(f"/api/v1/{path}", json=payload)
    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"]


def test_untrained_returns_409(tmp_path):
    response = create_app(tmp_path).test_client().post("/api/v1/forecast", json={})
    assert response.status_code == 409
