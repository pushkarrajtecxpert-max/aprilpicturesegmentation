from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from JSCPictures.atr_audit_compare_api import app


ROUTE_DETAILS: dict[tuple[str, str], dict[str, Any]] = {
    ("GET", "/"): {
        "request": "No body or parameters.",
        "headers": "No required headers; returns text/html.",
        "response": "Browser UI HTML document.",
        "statuses": "200 HTML page.",
        "dependencies": "FastAPI HTMLResponse.",
    },
    ("POST", "/api/load-atr-csv"): {
        "request": "Multipart form field `file`: ATR CSV, up to 50 MiB.",
        "headers": "Content-Type: multipart/form-data.",
        "response": "JSON: uploaded `filename` and `records_loaded` count.",
        "statuses": "200; 400 invalid CSV/name/encoding; 413 over 50 MiB; 422 missing file.",
        "dependencies": "CSV parser; in-memory active-record state.",
    },
    ("POST", "/api/load-ratings-csv"): {
        "request": "Multipart form field `file`: ratings CSV, up to 100 MiB.",
        "headers": "Content-Type: multipart/form-data.",
        "response": "JSON: uploaded `filename` and `pictures_with_ratings` count.",
        "statuses": "200; 400 invalid CSV/name/columns/encoding; 413 over 100 MiB; 422 missing file.",
        "dependencies": "CSV parser; in-memory active ratings and optional ratings/master CSVs.",
    },
    ("POST", "/api/run-audit-classifier"): {
        "request": "Required query parameter `jsc` (non-empty).",
        "headers": "No request body. Returns application/json.",
        "response": "JSON: JSC, downloaded/skipped image counts, skip reasons, predictions count, and log filename.",
        "statuses": "200; 400 no downloadable images; 404 unknown JSC; 422 missing/empty `jsc`; 500 script/model failure; 504 classifier timeout.",
        "dependencies": "ATR CSV; HTTPS blob URLs; classifier script; model-list CSV and model weights; subprocess; classifier log directory.",
    },
    ("GET", "/api/classifier-logs/{filename}"): {
        "request": "Required path parameter `filename` ending `_atr_classifications.csv`.",
        "headers": "No request body. Returns text/csv.",
        "response": "CSV classifier log file.",
        "statuses": "200; 400 invalid filename/path; 404 missing log.",
        "dependencies": "Local classifier log directory.",
    },
    ("GET", "/api/filters"): {
        "request": "Optional query parameters `jsc`, `domain`.",
        "headers": "No request body. Returns application/json.",
        "response": "JSON arrays: `jscs`, `domains`, `parameters`, and `audit_cycles`.",
        "statuses": "200; 500 ATR source unavailable/invalid.",
        "dependencies": "ATR CSV or CSV records uploaded in the current process.",
    },
    ("GET", "/api/atr-audit-comparison"): {
        "request": "Required query parameters `jsc`, `domain`, `parameter`; optional `audit_cycle`, `zone`.",
        "headers": "No request body. Returns application/json.",
        "response": "JSON: matching record/photo items, `positive_candidates_found`, and up to three `top_3_recommendations`.",
        "statuses": "200; 422 missing/empty required parameters; 500 ATR source unavailable/invalid.",
        "dependencies": "ATR CSV; ratings source; PositiveNegativeRanking.csv.",
    },
    ("POST", "/api/classify-picture"): {
        "request": "Required query parameters `jsc`, `domain`, `parameter`; multipart field `picture` (JPEG/PNG/WebP, up to 25 MiB).",
        "headers": "Content-Type: multipart/form-data.",
        "response": "JSON: image predictions and positive flag plus matching record/photo statuses.",
        "statuses": "200; 400 invalid image extension/content; 404 no matching records; 413 over 25 MiB; 422 missing parameters/file or no prediction; 500 missing script/model failure; 504 classifier timeout.",
        "dependencies": "ATR records; classifier script; model-list CSV and model weights; subprocess; PositiveNegativeRanking.csv.",
    },
    ("POST", "/api/predict-picture-parameter-ranking"): {
        "request": "Required multipart form fields `jsc`, `domain`, and `param`; file field `picture` (JPEG/PNG/WebP, up to 25 MiB).",
        "headers": "Content-Type: multipart/form-data.",
        "response": "JSON: top parameter prediction, requested-parameter match, ranking predictions, and positive/negative status.",
        "statuses": "200; 400 invalid image extension/content; 413 over 25 MiB; 422 missing form inputs or no usable prediction; 500 missing scripts/model list/ranking map or inference failure; 502 invalid parameter prediction output; 504 prediction timeout.",
        "dependencies": "Parameter segmentation/ResNet script and model weights; ranking script; model-list CSV and YOLO weights; PositiveNegativeRanking.csv; temporary image/output directories; subprocesses.",
    },
}


def build_inventory() -> list[dict[str, Any]]:
    schema = app.openapi()
    routes = []
    for path, path_item in schema["paths"].items():
        for method, operation in path_item.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete", "options", "head"}:
                continue
            method_upper = method.upper()
            details = ROUTE_DETAILS.get((method_upper, path), {})
            params = [
                {
                    "name": item["name"],
                    "in": item["in"],
                    "required": item.get("required", False),
                    "type": item.get("schema", {}).get("type", "string"),
                }
                for item in operation.get("parameters", [])
            ]
            body = operation.get("requestBody", {}).get("content", {})
            body_types = list(body)
            routes.append({
                "method": method_upper,
                "path": path,
                "operation_id": operation.get("operationId", ""),
                "parameters": params,
                "request_body_content_types": body_types,
                "auth": "None declared in OpenAPI; application has no authentication middleware.",
                "request": details.get("request", "See OpenAPI request schema."),
                "headers": details.get("headers", "No required headers documented."),
                "expected_response": details.get("response", "See OpenAPI response schema."),
                "responses": details.get("statuses", ", ".join(operation.get("responses", {}))),
                "dependencies": details.get("dependencies", "See route implementation."),
                "openapi_responses": sorted(operation.get("responses", {}).keys()),
            })
    return sorted(routes, key=lambda route: (route["path"], route["method"]))


def build_safe_test_cases() -> list[dict[str, Any]]:
    cases = []
    for route in build_inventory():
        path = route["path"]
        method = route["method"]
        if method == "GET" and path in {"/", "/api/filters"}:
            expected = 200
            reason = "Read-only route with optional or no inputs."
            url = path
        elif method == "GET" and path == "/api/classifier-logs/{filename}":
            expected = 400
            reason = "A deliberately invalid filename is rejected before file access."
            url = path.replace("{filename}", "invalid.txt")
        else:
            expected = 422
            reason = "Required parameters or multipart fields are intentionally omitted."
            url = path
        cases.append({
            "method": method,
            "path": url,
            "expected_status": expected,
            "reason": reason,
        })
    return cases


def markdown_inventory(routes: list[dict[str, Any]]) -> str:
    lines = [
        "# ATR Audit Comparison API Inventory",
        "",
        "Generated from the FastAPI OpenAPI schema plus the route's CSV/classifier contracts.",
        "Authentication is not configured. Bind to localhost unless an authenticated gateway is provided.",
        "",
        "| Method | Endpoint | Query/path parameters | Request body / headers | Expected response | HTTP statuses | Authentication | Dependencies |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for route in routes:
        params = ", ".join(
            f"`{item['name']}` ({item['in']}{', required' if item['required'] else ''})"
            for item in route["parameters"]
        ) or "None"
        body = route["request"].replace("|", "\\|")
        expected = route["expected_response"].replace("|", "\\|")
        lines.append(
            f"| {route['method']} | `{route['path']}` | {params} | {body}; {route['headers']} "
            f"| {expected} | {route['responses']} | {route['auth']} | {route['dependencies']} |"
        )
    lines.extend([
        "",
        "FastAPI also serves `/docs`, `/redoc`, and `/openapi.json` for interactive/documentation use; "
        "these documentation routes are excluded from the business API inventory.",
        "",
    ])
    return "\n".join(lines)


def write_inventory(output_dir: Path, markdown_path: Path | None = None) -> list[dict[str, Any]]:
    routes = build_inventory()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "api_inventory.json").write_text(
        json.dumps(routes, indent=2), encoding="utf-8"
    )
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown_inventory(routes), encoding="utf-8")
    return routes


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an OpenAPI-derived endpoint inventory.")
    parser.add_argument("--output", type=Path, default=Path("api_testing/reports"))
    parser.add_argument("--markdown", type=Path, default=Path("api_testing/API_INVENTORY.md"))
    args = parser.parse_args()
    routes = write_inventory(args.output, args.markdown)
    print(f"Wrote inventory for {len(routes)} routes to {args.markdown}")


if __name__ == "__main__":
    main()
