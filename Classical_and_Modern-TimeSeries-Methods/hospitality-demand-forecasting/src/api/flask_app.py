"""Flask REST API with Swagger UI (/apidocs), validation and JSONL latency telemetry."""
import argparse
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flasgger import Swagger, swag_from  # noqa: E402
from flask import Flask, g, jsonify, redirect, request  # noqa: E402
from flask_cors import CORS  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from src.api import schemas  # noqa: E402
from src.api.inference import ForecastError, InferenceService  # noqa: E402
from src.config import VERSION  # noqa: E402
from src.utils.logger import get_logger, log_event  # noqa: E402

log = get_logger("api")


def _swagger_schema(model):
    """Pydantic JSON schema -> Swagger 2.0 (inline refs, drop nullable unions)."""
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def convert(node):
        if isinstance(node, list):
            return [convert(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return convert(definitions[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            merged = {k: v for k, v in node.items() if k != "anyOf"}
            return convert({**merged, **options[0]})
        out = {k: convert(v) for k, v in node.items() if k not in ("examples", "const")}
        if "examples" in node:
            out["example"] = node["examples"][0]
        for bound, name in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
            if bound in out:
                out[name], out[bound] = out[bound], True
        return out

    return convert(schema)


def _spec(summary, tag, response=None, body=None):
    spec = {"tags": [tag], "summary": summary, "responses": {"200": {"description": "Success"}}}
    if response is not None:
        spec["responses"]["200"]["schema"] = _swagger_schema(response)
    if body is not None:
        spec["parameters"] = [{"in": "body", "name": "body", "required": True, "schema": _swagger_schema(body)}]
        spec["responses"]["400"] = {"description": "Request cannot be served"}
        spec["responses"]["422"] = {"description": "Validation error"}
    return spec


def create_app(service: InferenceService | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": ["http://127.0.0.1:8501", "http://localhost:8501"]}})
    Swagger(app, template={"info": {
        "title": "Hospitality Demand Forecasting API", "version": VERSION,
        "description": "Room nights and room revenue over (stay_date, days_to_arrival)."}})
    service = service or InferenceService()

    @app.before_request
    def start_timer():
        g.start = time.perf_counter()
        g.request_id = uuid.uuid4().hex[:12]

    @app.after_request
    def log_request(response):
        if request.path.startswith("/api/"):
            latency = (time.perf_counter() - g.start) * 1000
            log_event("flask_api.jsonl", "request", request_id=g.request_id, method=request.method,
                      path=request.path, status=response.status_code, latency_ms=round(latency, 2))
            response.headers["X-Request-ID"] = g.request_id
        return response

    @app.errorhandler(ValidationError)
    def invalid(exc):
        errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return jsonify(error="validation_error", details=errors), 422

    @app.errorhandler(ForecastError)
    def unservable(exc):
        return jsonify(error="forecast_error", details=str(exc)), 400

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.name, details=exc.description), exc.code
        log.exception("unhandled error")
        return jsonify(error="internal_error", details="See server log", request_id=g.request_id), 500

    def body(model):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ForecastError("Request body must be a JSON object")
        return model.model_validate(payload)

    @app.get("/")
    def root():
        return redirect("/apidocs/")

    @app.get("/api/v1/health")
    @swag_from(_spec("Service, GPU and artifact status", "system", schemas.HealthResponse))
    def health():
        return jsonify(service.health())

    @app.get("/api/v1/metadata")
    @swag_from(_spec("Properties, segments, capacities and sample scenarios", "system", schemas.MetadataResponse))
    def metadata():
        return jsonify(service.metadata())

    @app.post("/api/v1/forecast/trajectory")
    @swag_from(_spec("Remaining booking curve, marginal ADR and expected revenue", "forecast",
                     schemas.TrajectoryResponse, schemas.TrajectoryRequest))
    def trajectory():
        return jsonify(service.trajectory(body(schemas.TrajectoryRequest)))

    @app.post("/api/v1/forecast/flow")
    @swag_from(_spec("Stage-by-stage trace of one stay date with metrics at each stage", "forecast",
                     schemas.FlowResponse, schemas.FlowRequest))
    def flow():
        return jsonify(service.flow(body(schemas.FlowRequest)))

    @app.post("/api/v1/forecast/batch")
    @swag_from(_spec("Property rollout with hierarchical reconciliation", "forecast",
                     schemas.BatchResponse, schemas.BatchRequest))
    def batch():
        return jsonify(service.batch(body(schemas.BatchRequest)))

    @app.get("/api/v1/benchmarks")
    @swag_from(_spec("Persisted rolling-origin backtest metrics", "evaluation"))
    def benchmarks():
        return jsonify(service.benchmarks())

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app = create_app()
    log.info("serving on http://%s:%d (docs at /apidocs)", args.host, args.port)
    try:
        from waitress import serve
    except ImportError:
        app.run(host=args.host, port=args.port, threaded=True)
    else:
        serve(app, host=args.host, port=args.port, threads=4)


if __name__ == "__main__":
    main()
