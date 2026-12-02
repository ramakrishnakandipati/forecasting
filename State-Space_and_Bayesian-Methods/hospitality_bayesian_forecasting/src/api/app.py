"""Flask REST API with Swagger UI at /apidocs."""

from __future__ import annotations

import argparse
import logging
from typing import Any

from flasgger import Swagger
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from src.pipeline.orchestrator import ForecastingService, StateError
from src.utils.config import load_settings
from src.utils.hardware import log_hardware

log = logging.getLogger("hbf.api")


def _body() -> dict[str, Any]:
    payload = request.get_json(silent=True)
    if payload is None:
        if request.get_data():
            raise ValueError("request body must be valid JSON")
        return {}
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def _number(body: dict[str, Any], key: str, cast: type, default: Any = None) -> Any:
    value = body.get(key)
    if value is None or value == "":
        return default
    try:
        return cast(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{key}' must be a number") from exc


def create_app(service: ForecastingService | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    app.json.sort_keys = False
    svc = service or ForecastingService()
    app.config["SERVICE"] = svc
    Swagger(app, config={"auth": {}}, merge=True, template={
        "info": {"title": "Hospitality State Space & Bayesian Demand Forecasting API",
                 "version": "1.0.0"}})

    @app.errorhandler(ValueError)
    def bad_request(exc: ValueError):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(StateError)
    def conflict(exc: StateError):
        return jsonify(error=str(exc)), 409

    @app.errorhandler(Exception)
    def failure(exc: Exception):
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.description), exc.code
        log.exception("unhandled error")
        return jsonify(error="internal error, see server log"), 500

    @app.get("/api/health")
    def health():
        """Service health, GPU device and model artifact status.
        ---
        tags: [system]
        responses:
          200: {description: Health payload}
        """
        return jsonify(status="ok", hardware=svc.hardware, **svc.status())

    @app.post("/api/data/generate")
    def generate():
        """Generate synthetic booking-pace data (this discards any trained model).
        ---
        tags: [data]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                capacity: {type: integer, example: 300}
                seed: {type: integer, example: 42}
                history_days: {type: integer, example: 275}
                n_stay_days: {type: integer, example: 365}
                renovation: {type: object, example: {enabled: true, start_day: 90, duration: 30}}
                competitor: {type: object, example: {enabled: true, start_day: 200}}
                events: {type: object, example: {enabled: true, start_days: [40, 300], duration: 3}}
        responses:
          200: {description: Dataset summary}
          400: {description: Invalid option}
        """
        try:
            return jsonify(svc.generate(_body()))
        except (TypeError, KeyError) as exc:
            raise ValueError(f"invalid data option: {exc}") from exc

    @app.get("/api/data/summary")
    def summary():
        """Booking curves, pickup heatmap and structural break timeline.
        ---
        tags: [data]
        parameters:
          - {in: query, name: segment, type: string}
        responses:
          200: {description: Summary payload}
          409: {description: No data yet}
        """
        return jsonify(svc.data_summary(request.args.get("segment")))

    @app.post("/api/train")
    def train():
        """Train the Kalman filter and the hierarchical Bayesian model.
        ---
        tags: [models]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                mode: {type: string, enum: [svi, nuts], example: svi}
                backtest: {type: boolean, example: true}
                async: {type: boolean, description: "defaults to true for nuts"}
        responses:
          200: {description: Training result with CRPS, WAPE, pinball loss and coverage}
          202: {description: Job accepted}
          409: {description: No data, or a job is already running}
        """
        body = _body()
        mode = str(body.get("mode", "svi")).lower()
        backtest = bool(body.get("backtest", True))
        if bool(body.get("async", mode == "nuts")):
            return jsonify(svc.start_training(mode, backtest)), 202
        return jsonify(svc.train(mode, backtest))

    @app.get("/api/train/<job_id>")
    def train_status(job_id: str):
        """Status of an asynchronous training job.
        ---
        tags: [models]
        parameters:
          - {in: path, name: job_id, type: string, required: true}
        responses:
          200: {description: Job status}
          404: {description: Unknown job}
        """
        try:
            return jsonify(svc.job(job_id))
        except KeyError:
            return jsonify(error="unknown job id"), 404

    @app.get("/api/model/diagnostics")
    def diagnostics():
        """Posterior diagnostics, lead-time curves, shrinkage and backtest metrics.
        ---
        tags: [models]
        responses:
          200: {description: Diagnostics payload}
          409: {description: No trained model}
        """
        return jsonify(svc.diagnostics())

    @app.get("/api/flow")
    def flow():
        """Two worked examples traced through every stage, with metrics.
        ---
        tags: [forecast]
        responses:
          200: {description: Per-stage metrics for examples A and B, plus backtest metrics}
          409: {description: No trained model}
        """
        return jsonify(svc.flow())

    @app.post("/api/kalman/nightly-update")
    def nightly():
        """Apply one new booking-date snapshot to the Kalman filter.
        ---
        tags: [kalman]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                snapshot_date: {type: string, description: "must be the day after as_of_date"}
                shock_multiplier: {type: number, example: 2.0}
                segment: {type: string, description: "segment to shock; all if omitted"}
                records:
                  type: array
                  description: "real snapshot; unlisted open stay dates had no activity"
                  items:
                    type: object
                    properties:
                      stay_date: {type: string}
                      segment: {type: string}
                      arrivals: {type: number}
                      cancels: {type: number}
        responses:
          200: {description: Before and after forecast shifts}
          409: {description: No model, or snapshot out of order}
        """
        body = _body()
        records = body.get("records")
        if records is not None and not isinstance(records, list):
            raise ValueError("records must be a list")
        return jsonify(svc.nightly_update(
            body.get("snapshot_date"), _number(body, "shock_multiplier", float, 1.0),
            body.get("segment"), records))

    @app.get("/api/kalman/trace")
    def trace():
        """Filtered and smoothed arrival path for one stay date and segment.
        ---
        tags: [kalman]
        parameters:
          - {in: query, name: stay_date, type: string, required: true}
          - {in: query, name: segment, type: string, required: true}
        responses:
          200: {description: Path with 80 percent band}
        """
        return jsonify(svc.kalman_trace(request.args.get("stay_date", ""),
                                        request.args.get("segment", "")))

    @app.post("/api/forecast")
    def forecast():
        """Probabilistic room-night and revenue forecast with overbooking advice.
        ---
        tags: [forecast]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                start_date: {type: string, example: "2026-12-01"}
                end_date: {type: string, example: "2026-12-31"}
                segment: {type: string, example: OTA}
                lead_time: {type: integer, description: "returns pickup within that lead bucket"}
                walk_cost: {type: number, example: 350}
                spoil_cost: {type: number, example: 180}
                group_size: {type: integer, description: "adds displacement analysis"}
        responses:
          200: {description: "P10, P25, P50, P75, P80, P90 and mean"}
          400: {description: Invalid filter}
          409: {description: No trained model}
        """
        body = _body()
        return jsonify(svc.forecast(
            body.get("start_date"), body.get("end_date"), body.get("segment"),
            _number(body, "lead_time", int), _number(body, "walk_cost", float),
            _number(body, "spoil_cost", float), _number(body, "group_size", int, 0)))

    @app.post("/api/simulate-break")
    def simulate():
        """Counterfactual scenario for a renovation, citywide event or competitor entry.
        ---
        tags: [forecast]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [break_type, start_date]
              properties:
                break_type: {type: string, enum: [renovation, citywide_event, competitor_entry]}
                start_date: {type: string, example: "2026-12-10"}
                duration_days: {type: integer, example: 30}
        responses:
          200: {description: Baseline and scenario quantiles}
          400: {description: Invalid scenario}
        """
        body = _body()
        if not body.get("start_date"):
            raise ValueError("start_date is required")
        return jsonify(svc.simulate_break(
            str(body.get("break_type")), str(body["start_date"]),
            _number(body, "duration_days", int, 30), body.get("view_end")))

    return app


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Forecasting API")
    parser.add_argument("--host", default=settings["api"]["host"])
    parser.add_argument("--port", type=int, default=settings["api"]["port"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = create_app()
    log_hardware()
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
