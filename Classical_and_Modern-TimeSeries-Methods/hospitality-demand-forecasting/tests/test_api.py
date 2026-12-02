"""API tests against the trained artifacts (run the pipeline first)."""
import pytest

from src.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "suite_meta.json").exists(),
                                reason="run scripts/run_pipeline.py first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from src.api.flask_app import create_app
    from src.utils import logger

    with pytest.MonkeyPatch.context() as patch:  # keep test traffic out of the live API log
        patch.setattr(logger, "LOGS_DIR", tmp_path_factory.mktemp("logs"))
        yield create_app().test_client()


@pytest.fixture(scope="module")
def payload(client):
    scenario = client.get("/api/v1/metadata").get_json()["scenarios"][0]
    return {k: v for k, v in scenario.items() if k != "name"}


def test_health_metadata_benchmarks(client):
    assert client.get("/api/v1/health").get_json()["status"] == "ok"
    assert len(client.get("/api/v1/metadata").get_json()["properties"]) == 3
    assert client.get("/api/v1/benchmarks").get_json()["metrics"]
    assert client.get("/apispec_1.json").status_code == 200


@pytest.mark.parametrize("model", ["ensemble", "tft", "nhits", "xgboost", "mult_pickup"])
def test_trajectory(client, payload, model):
    body = client.post("/api/v1/forecast/trajectory", json={**payload, "model_name": model}).get_json()
    assert [p["lead_time"] for p in body["trajectory"]] == list(range(payload["current_lead_time"], -1, -1))
    assert all(p["p10"] <= p["p50"] + 1e-3 <= p["p90"] + 2e-3 for p in body["trajectory"])
    expected = body["current_otb_revenue"] + body["pickup_rooms"] * body["marginal_adr"]
    assert body["total_revenue"] == pytest.approx(expected)


def test_overrides_and_future_date(client, payload):
    body = client.post("/api/v1/forecast/trajectory", json={
        **payload, "current_otb_rooms": 50, "current_otb_revenue": 20000, "published_bar": 399,
        "event_flag": 0}).get_json()
    assert body["current_otb_rooms"] == pytest.approx(50)
    assert body["current_otb_revenue"] == pytest.approx(20000)
    assert body["published_bar"] == pytest.approx(399)
    last = client.get("/api/v1/metadata").get_json()["max_stay_date"]
    future = client.post("/api/v1/forecast/trajectory", json={**payload, "stay_date": last}).get_json()
    assert future["data_status"] == "future" and future["actual_final"] is None


def test_batch_is_coherent(client, payload):
    body = client.post("/api/v1/forecast/batch", json={
        "property_id": payload["property_id"], "start_date": "2026-11-01", "n_days": 3}).get_json()
    assert len(body["rows"]) == 12
    for agg in (a for a in body["aggregates"] if a["level"] == "property"):
        total = sum(r["reconciled_rooms"] for r in body["rows"] if r["stay_date"] == agg["stay_date"])
        assert total == pytest.approx(agg["reconciled_rooms"], abs=1e-6)


@pytest.mark.parametrize("change,status", [
    ({"current_lead_time": 0}, 422), ({"model_name": "arima"}, 422), ({"property_id": "NOPE"}, 400),
    ({"stay_date": "2030-01-01"}, 400), ({"current_otb_rooms": 10000}, 400), ({"extra": 1}, 422)])
def test_bad_requests(client, payload, change, status):
    assert client.post("/api/v1/forecast/trajectory", json={**payload, **change}).status_code == status


def test_non_json_body(client):
    assert client.post("/api/v1/forecast/batch", data="nope").status_code == 400


def test_flow_has_two_examples_with_stage_metrics(client):
    examples = client.get("/api/v1/metadata").get_json()["flow_examples"]
    assert len(examples) == 2
    censored = []
    for example in examples:
        request = {k: v for k, v in example.items() if k != "name"}
        body = client.post("/api/v1/forecast/flow", json=request).get_json()
        censored.append(body["data"]["censored"])
        assert {f["model"] for f in body["forecasts"]} >= {"ensemble", "mult_pickup", "nhits"}
        revenue = body["revenue"]
        assert revenue["forecast_revenue"] == pytest.approx(
            revenue["otb_revenue"] + revenue["sellable_pickup"] * revenue["marginal_adr"])
        assert body["stage_metrics"]["models"] and body["stage_metrics"]["reconciliation"]
    assert censored == [True, False]


def test_flow_rejects_dates_outside_backtest(client, payload):
    request = {k: payload[k] for k in ("property_id", "market_segment")}
    response = client.post("/api/v1/forecast/flow", json={**request, "stay_date": "2025-06-01"})
    assert response.status_code == 400
