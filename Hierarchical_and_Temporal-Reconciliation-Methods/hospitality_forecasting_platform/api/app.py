"""Flask application factory with Swagger UI at /apidocs.  Run: python -m api.app"""
from pathlib import Path

from flasgger import Swagger
from flask import Flask, redirect
from flask_cors import CORS

from api.routes import TrainingJob, bp
from config import settings
from src.pipeline.serving import ForecastService
from src.utils.gpu_utils import NativeThread

_NATIVE = NativeThread()


def create_app(artifact_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(SERVICE=ForecastService(artifact_dir), TRAINING=TrainingJob(), NATIVE=_NATIVE,
                      MAX_CONTENT_LENGTH=1_000_000)
    # Browsers may only call the API from the local workbench.
    CORS(app, resources={r"/api/*": {"origins": [f"http://localhost:{settings.UI_PORT}",
                                                 f"http://127.0.0.1:{settings.UI_PORT}"]}})
    app.register_blueprint(bp)
    # flasgger renders a missing auth block as the JavaScript literal `None`, which breaks the page.
    Swagger(app, config={"auth": {}}, merge=True,
            template={"info": {"title": "Hospitality Demand & Revenue Forecasting API", "version": "1.0.0"}})
    app.add_url_rule("/", "root", lambda: redirect("/apidocs/"))
    return app


if __name__ == "__main__":
    create_app().run(host=settings.API_HOST, port=settings.API_PORT, threaded=True)
