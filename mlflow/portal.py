"""Serve a read-only HTML portal for an MLflow tracking server."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse, urlsplit, urlunsplit

from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient


PORTAL_HTML = Path(__file__).with_name("portal.html")


def timestamp(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()


def display_tracking_uri(uri: str) -> str:
    parsed = urlsplit(uri)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def serialize_experiment(experiment) -> dict:
    return {
        "id": experiment.experiment_id,
        "name": experiment.name,
        "lifecycle_stage": experiment.lifecycle_stage,
    }


def serialize_run(run) -> dict:
    return {
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "run_name": run.data.tags.get("mlflow.runName", run.info.run_id),
        "status": run.info.status,
        "start_time": timestamp(run.info.start_time),
        "end_time": timestamp(run.info.end_time),
        "metrics": run.data.metrics,
        "params": run.data.params,
        "tags": run.data.tags,
    }


def serialize_model_version(version) -> dict:
    return {
        "version": version.version,
        "status": version.status,
        "stage": getattr(version, "current_stage", None),
        "run_id": version.run_id,
        "source": version.source,
        "creation_timestamp": timestamp(version.creation_timestamp),
        "last_updated_timestamp": timestamp(version.last_updated_timestamp),
        "description": version.description,
    }


def serialize_registered_model(model) -> dict:
    return {
        "name": model.name,
        "description": model.description,
        "creation_timestamp": timestamp(model.creation_timestamp),
        "last_updated_timestamp": timestamp(model.last_updated_timestamp),
        "versions": [
            serialize_model_version(version)
            for version in (model.latest_versions or [])
        ],
    }


def create_handler(client: MlflowClient, tracking_uri: str):
    class PortalHandler(BaseHTTPRequestHandler):
        def _json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, error: Exception) -> None:
            self._json({"error": str(error)}, status=502)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/":
                try:
                    body = PORTAL_HTML.read_bytes()
                except OSError as error:
                    self._error(error)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/health":
                self._json({"tracking_uri": display_tracking_uri(tracking_uri)})
                return

            try:
                if path == "/api/experiments":
                    experiments = client.search_experiments(
                        view_type=ViewType.ACTIVE_ONLY,
                        max_results=1000,
                    )
                    self._json({
                        "experiments": [
                            serialize_experiment(item) for item in experiments
                        ]
                    })
                    return

                if path == "/api/runs":
                    experiment_id = query.get("experiment_id", [""])[0]
                    if not experiment_id:
                        self._json({"error": "experiment_id is required."}, 400)
                        return
                    limit = min(max(int(query.get("limit", ["50"])[0]), 1), 100)
                    page_token = query.get("page_token", [None])[0] or None
                    runs = client.search_runs(
                        experiment_ids=[experiment_id],
                        max_results=limit,
                        order_by=["attributes.start_time DESC"],
                        page_token=page_token,
                    )
                    self._json({
                        "runs": [serialize_run(run) for run in runs],
                        "next_page_token": runs.token,
                    })
                    return

                if path.startswith("/api/runs/"):
                    run_id = unquote(path.removeprefix("/api/runs/"))
                    self._json({"run": serialize_run(client.get_run(run_id))})
                    return

                if path == "/api/models":
                    page_token = query.get("page_token", [None])[0] or None
                    models = client.search_registered_models(
                        max_results=100,
                        page_token=page_token,
                    )
                    self._json({
                        "models": [
                            serialize_registered_model(model) for model in models
                        ],
                        "next_page_token": models.token,
                    })
                    return

                if path.startswith("/api/models/"):
                    name = unquote(path.removeprefix("/api/models/"))
                    self._json({
                        "model": serialize_registered_model(
                            client.get_registered_model(name)
                        )
                    })
                    return
            except (TypeError, ValueError) as error:
                self._json({"error": str(error)}, 400)
                return
            except Exception as error:
                self._error(error)
                return

            self._json({"error": "Not found."}, 404)

        def log_message(self, format: str, *args) -> None:
            super().log_message(format, *args)

    return PortalHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open the read-only MLflow portal.")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        help="MLflow tracking server URI (defaults to MLFLOW_TRACKING_URI).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Portal bind address.")
    parser.add_argument("--port", type=int, default=8001, help="Portal port.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = MlflowClient(tracking_uri=args.tracking_uri)
    server = ThreadingHTTPServer(
        (args.host, args.port),
        create_handler(client, args.tracking_uri),
    )
    print(f"MLflow portal: http://{args.host}:{args.port}")
    print(f"Tracking server: {display_tracking_uri(args.tracking_uri)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MLflow portal.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
