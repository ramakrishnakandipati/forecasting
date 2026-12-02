"""REST endpoints under /api/v1. Docstrings are the Swagger (OpenAPI 2) specification."""
import math
import subprocess
import sys
import threading
import time
import uuid

from flask import Blueprint, current_app, jsonify, request

from config import settings
from src.pipeline.serving import NotTrainedError
from src.utils import gpu_utils

bp = Blueprint("api", __name__, url_prefix="/api/v1")
STARTED = time.time()


class TrainingJob:
    """Runs the training pipeline in a subprocess so serving stays responsive and crash-isolated."""

    def __init__(self):
        self._lock = threading.Lock()
        self.process = None
        self.state = {"status": "idle", "job_id": None, "log": []}

    def start(self, args: list) -> str | None:
        with self._lock:
            if self.state["status"] == "running":
                return None
            job_id = uuid.uuid4().hex[:8]
            self.state = {"status": "running", "job_id": job_id, "log": [], "started": time.time()}
            self.process = subprocess.Popen(
                [sys.executable, "-m", "src.pipeline.train_predict", *args], cwd=settings.ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        threading.Thread(target=self._watch, args=(self.process, self.state), daemon=True).start()
        return job_id

    @staticmethod
    def _watch(process, state):
        for line in process.stdout:
            state["log"] = (state["log"] + [line.rstrip()])[-40:]
        code = process.wait()
        state["finished"] = time.time()
        state["status"] = "succeeded" if code == 0 else "failed"

    def snapshot(self) -> dict:
        out = dict(self.state)
        if "started" in out:
            out["elapsed_seconds"] = round(out.get("finished", time.time()) - out["started"], 1)
        return out


def _service():
    return current_app.config["SERVICE"]


def _compute(fn, *args):
    """Run CUDA linear algebra on the single long-lived native thread."""
    return current_app.config["NATIVE"].run(fn, *args)


def _body(allowed: set) -> dict:
    data = request.get_json(silent=True)
    if data is None:
        if request.get_data():
            raise ValueError("request body must be valid JSON")
        data = {}
    if not isinstance(data, dict):
        raise ValueError("request body must be a JSON object")
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    return data


def _integer(data: dict, key: str, default: int, low: int, high: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    return value


def _date(data: dict, key: str):
    value = data.get(key)
    if value is None:
        return None
    try:
        time.strptime(value, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a date formatted YYYY-MM-DD") from None
    return value


@bp.errorhandler(ValueError)
def _bad_request(exc):
    return jsonify(error=str(exc)), 400


@bp.errorhandler(NotTrainedError)
def _not_trained(exc):
    return jsonify(error=str(exc)), 409


@bp.get("/health")
def health():
    """Service, GPU and artifact status.
    ---
    tags: [system]
    responses:
      200: {description: Health report}
    """
    meta = _service().load()["meta"] if _service().ready() else None
    return jsonify(status="ok", uptime_seconds=round(time.time() - STARTED, 1),
                   gpu=_compute(gpu_utils.gpu_info), artifacts_ready=_service().ready(), model=meta)


@bp.post("/train")
def train():
    """Start a background training run (simulate, unconstrain, train, estimate W_h).
    ---
    tags: [training]
    parameters:
      - in: body
        name: body
        schema:
          type: object
          properties:
            n_days: {type: integer, example: 1460}
            capacity: {type: integer, example: 250}
            horizon_days: {type: integer, example: 120}
            use_gpu: {type: boolean, example: true}
            fast: {type: boolean, example: false}
    responses:
      202: {description: Training accepted; poll /api/v1/train/status}
      400: {description: Invalid parameters}
      409: {description: A training run is already in progress}
    """
    data = _body({"n_days", "capacity", "horizon_days", "use_gpu", "fast"})
    args = ["--n-days", str(_integer(data, "n_days", settings.N_DAYS, settings.MIN_DAYS, settings.MAX_DAYS)),
            "--capacity", str(_integer(data, "capacity", settings.CAPACITY, 20, 5000)),
            "--horizon-days", str(_integer(data, "horizon_days", settings.MAX_HORIZON, 1,
                                           settings.MAX_HORIZON))]
    for key, flag, default, wanted in (("use_gpu", "--cpu", True, False), ("fast", "--fast", False, True)):
        value = data.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false")
        if value is wanted:
            args.append(flag)
    job_id = current_app.config["TRAINING"].start(args)
    if job_id is None:
        return jsonify(error="a training run is already in progress"), 409
    return jsonify(job_id=job_id, status="running", status_url="/api/v1/train/status"), 202


@bp.get("/train/status")
def train_status():
    """State and recent log lines of the latest training run.
    ---
    tags: [training]
    responses:
      200: {description: Job state}
    """
    return jsonify(current_app.config["TRAINING"].snapshot())


@bp.post("/forecast")
def forecast():
    """Base and reconciled Room Nights, ADR and Revenue for all 21 nodes.
    ---
    tags: [forecasting]
    parameters:
      - in: body
        name: body
        schema:
          type: object
          properties:
            method: {type: string, enum: [mint, bottom_up, top_down], example: mint}
            start_date: {type: string, example: "2026-12-01"}
            end_date: {type: string, example: "2026-12-14"}
    responses:
      200: {description: Node-level forecasts with coherence audit}
      400: {description: Invalid parameters}
      409: {description: Model not trained}
    """
    data = _body({"method", "start_date", "end_date"})
    return jsonify(_compute(_service().forecast, _date(data, "start_date"), _date(data, "end_date"),
                            data.get("method", "mint")))


@bp.post("/reconcile")
def reconcile_endpoint():
    """Reconcile caller-supplied base room nights (the values to forecast at one horizon).
    ---
    tags: [forecasting]
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [base]
          properties:
            base: {type: object, description: "node name -> number or list, for every open node"}
            method: {type: string, enum: [mint, bottom_up, top_down]}
            horizon: {type: integer, example: 120}
    responses:
      200: {description: Coherent values}
      400: {description: Invalid parameters}
    """
    data = _body({"base", "method", "horizon"})
    base = data.get("base")
    if not isinstance(base, dict):
        raise ValueError("base must be an object mapping node names to values")
    try:
        for value in base.values():
            for item in value if isinstance(value, list) else [value]:
                if not math.isfinite(float(item)):
                    raise ValueError
    except (TypeError, ValueError):
        raise ValueError("base values must be finite numbers") from None
    horizon = _integer(data, "horizon", settings.MAX_HORIZON, 1, settings.MAX_HORIZON)
    return jsonify(_compute(_service().reconcile_custom, base, data.get("method", "mint"), horizon))


@bp.post("/simulate-scenario")
def scenario():
    """Apply demand or competitor-rate shocks and re-reconcile the whole hierarchy.
    ---
    tags: [forecasting]
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [shocks]
          properties:
            shocks:
              type: array
              items:
                type: object
                properties:
                  segment: {type: string, example: Group}
                  bucket: {type: string, example: "31-90d"}
                  demand_pct: {type: number, example: 25}
                  competitor_rate_pct: {type: number, example: 0}
            method: {type: string, enum: [mint, bottom_up, top_down]}
            start_date: {type: string}
            end_date: {type: string}
    responses:
      200: {description: Before and after at every node}
      400: {description: Invalid parameters}
    """
    data = _body({"shocks", "method", "start_date", "end_date"})
    shocks = data.get("shocks")
    if not isinstance(shocks, list) or not all(isinstance(s, dict) for s in shocks):
        raise ValueError("shocks must be a list of objects")
    for shock in shocks:
        for key in ("demand_pct", "competitor_rate_pct"):
            value = shock.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
    return jsonify(_compute(_service().simulate_scenario, shocks, _date(data, "start_date"),
                            _date(data, "end_date"), data.get("method", "mint")))


@bp.get("/metrics")
def metrics():
    """Out-of-sample MAPE, RMSE and WAPE by hierarchy level, Base vs. reconciled.
    ---
    tags: [evaluation]
    responses:
      200: {description: Metrics}
      409: {description: Model not trained}
    """
    return jsonify(_service().metrics())


@bp.get("/flow")
def flow():
    """End-to-end trace of two out-of-sample examples with metrics at each stage.
    ---
    tags: [evaluation]
    responses:
      200: {description: Examples and overall metrics}
      409: {description: Model not trained}
    """
    return jsonify(_service().flow())


@bp.get("/history")
def history():
    """Property-level constrained vs. EM-unconstrained demand history.
    ---
    tags: [evaluation]
    parameters:
      - {in: query, name: days, type: integer, default: 180}
    responses:
      200: {description: Daily series}
    """
    return jsonify(_service().history(request.args.get("days", 180, type=int)))


@bp.get("/diagnostics")
def diagnostics():
    """Residual correlation matrix of W_h for the band containing a horizon.
    ---
    tags: [evaluation]
    parameters:
      - {in: query, name: horizon, type: integer, default: 120}
    responses:
      200: {description: Correlation matrix}
      400: {description: Invalid horizon}
    """
    return jsonify(_service().diagnostics(request.args.get("horizon", settings.MAX_HORIZON, type=int)))
