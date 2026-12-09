"""
MarketLens AI Flask Application Entrypoint.

Serves both the JSON REST API (`/api/*`, `/health`) and the compiled React SPA
from `STATIC_DIR` (`frontend/build`) so the entire application runs in a single
container on free hosting tiers (Render Free Web Service, <=512 MB RAM).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

load_dotenv()

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent
for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.logging_config import configure_logging  # noqa: E402
from core.settings import settings  # noqa: E402
from routes.analysis_routes import _health_payload, analysis_routes  # noqa: E402
from routes.stock_routes import stock_routes  # noqa: E402

configure_logging()
logger = logging.getLogger("marketlens.app")


def create_app() -> Flask:
    static_dir = os.path.abspath(settings.STATIC_DIR)
    has_spa = os.path.isdir(static_dir) and os.path.isfile(os.path.join(static_dir, "index.html"))

    app = Flask(
        __name__,
        static_folder=static_dir if has_spa else None,
        static_url_path="",
    )
    app.config["MAX_CONTENT_LENGTH"] = settings.MAX_CONTENT_LENGTH

    allowed_origins = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:10000").split(",")
        if o.strip()
    ]
    CORS(app, resources={r"/api/*": {"origins": allowed_origins}, r"/health": {"origins": allowed_origins}})

    @app.route("/health", methods=["GET"])
    def root_health():
        return jsonify(_health_payload())

    @app.errorhandler(413)
    def payload_too_large(_exc):
        return jsonify({"error": "Request payload exceeds maximum allowed size"}), 413

    @app.errorhandler(500)
    def internal_error(exc):
        logger.exception("Unhandled server error: %s", exc)
        return jsonify({"error": "Internal server error"}), 500

    app.register_blueprint(stock_routes, url_prefix="/api")
    app.register_blueprint(analysis_routes, url_prefix="/api")

    # Serve React frontend from the same origin (with client-side router fallback)
    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def serve_spa(path: str):
        if path.startswith("api/") or path == "health":
            return jsonify({"error": "Endpoint not found"}), 404
        if has_spa:
            candidate = os.path.join(static_dir, path)
            if path and os.path.isfile(candidate):
                return send_from_directory(static_dir, path)
            return send_from_directory(static_dir, "index.html")
        return jsonify(
            {
                "service": "MarketLens AI API",
                "health": "/health",
                "endpoints": [
                    "/api/stocks",
                    "/api/history",
                    "/api/forecast",
                    "/api/model-info",
                    "/api/model-comparison",
                    "/api/explainability",
                    "/api/sentiment",
                    "/api/research",
                    "/api/data-status",
                ],
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
