from __future__ import annotations

import csv
import io
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile

from .auth import Admin, Principal, Viewer, current_principal
from .backend_client import BackendClient, BackendError
from .config import PORTAL_ROOT, ROOT, settings
from .repository import SQLitePortalRepository, utc_now
from .security import json_for_history
from .test_runner import FixedPytestRunner, TEST_TARGETS


repository = SQLitePortalRepository(settings.database_path)
backend = BackendClient(settings)
test_runner = FixedPytestRunner(repository, settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await test_runner.shutdown()


app = FastAPI(
    title="ATR Management Portal",
    version="1.0.0",
    description="A separate authenticated portal for the ATR business API.",
    lifespan=lifespan,
    docs_url="/portal/docs",
    redoc_url=None,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id")
    if not request_id or len(request_id) > 100 or any(ord(c) < 33 for c in request_id):
        request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlsplit
            try:
                parsed = urlsplit(origin)
                if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != request.headers.get(
                    "host", ""
                ).lower() or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                    return Response("Cross-origin state changes are not allowed", status_code=403)
            except ValueError:
                return Response("Invalid Origin", status_code=403)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


app.mount(
    "/portal/assets",
    StaticFiles(directory=str(PORTAL_ROOT / "frontend" / "assets")),
    name="portal-assets",
)


class ExecutionRequest(BaseModel):
    method: str = Field(min_length=3, max_length=10)
    path: str = Field(min_length=1, max_length=500)
    query: dict[str, Any] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    body: Any = None


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/portal", response_class=HTMLResponse, include_in_schema=False)
async def portal_page():
    return FileResponse(PORTAL_ROOT / "frontend" / "index.html")


@app.get("/healthz", include_in_schema=False)
async def health():
    return {"status": "ok"}


@app.get("/portal/api/me")
async def whoami(principal: Viewer):
    return {"user_id": principal.user_id, "role": principal.role}


@app.get("/portal/api/config")
async def portal_config(_: Viewer):
    return {"backend": settings.backend_base_url, "auth_configured": settings.auth_configured}


@app.get("/portal/api/openapi")
async def discover(_: Viewer):
    document = await backend.openapi()
    return {"title": document.get("info", {}).get("title", ""),
            "version": document.get("info", {}).get("version", ""),
            "operations": backend.operations(document),
            "schemas": document.get("components", {}).get("schemas", {})}


@app.post("/portal/api/execute")
async def execute(
    request: Request,
    principal: Principal = Depends(current_principal),
):
    if principal.role not in {"operator", "admin"}:
        raise HTTPException(403, "Operator role is required")
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > settings.max_upload_bytes + 1024 * 1024:
        raise HTTPException(413, "Request exceeds configured size limit")
    try:
        form = await request.form(max_files=10, max_fields=100,
                                  max_part_size=settings.max_upload_bytes)
    except Exception as exc:
        raise HTTPException(400, "Invalid multipart execution request") from exc
    try:
        return await _execute_form(request, form, principal)
    finally:
        await form.close()


async def _execute_form(request: Request, form, principal: Principal):
    spec = form.get("spec")
    if not isinstance(spec, str):
        raise HTTPException(400, "Request specification is required")
    if len(spec) > 128_000:
        raise HTTPException(413, "Request specification is too large")
    try:
        parsed = ExecutionRequest.model_validate_json(spec)
    except Exception as exc:
        raise HTTPException(400, "Invalid execution request specification") from exc
    files: list[tuple[str, str, bytes, str]] = []
    total_size = 0
    for field_name, upload in form.multi_items():
        if not isinstance(upload, UploadFile):
            continue
        content = await upload.read(settings.max_upload_bytes - total_size + 1)
        await upload.close()
        total_size += len(content)
        if total_size > settings.max_upload_bytes:
            raise HTTPException(413, "Upload exceeds configured size limit")
        files.append((
            field_name, upload.filename or "upload.bin",
            content, upload.content_type or "application/octet-stream",
        ))
    started = time.perf_counter()
    timestamp = utc_now()
    try:
        document = await backend.openapi()
        result = await backend.execute(
            method=parsed.method, path=parsed.path, query=parsed.query,
            headers=parsed.headers, body=parsed.body, files=files, openapi=document,
            timeout_seconds=(
                settings.classifier_timeout_seconds
                if parsed.path in {
                    "/api/run-audit-classifier",
                    "/api/classify-picture",
                    "/api/predict-picture-parameter-ranking",
                }
                else None
            ),
        )
        elapsed = (time.perf_counter() - started) * 1000
        outcome = "success" if result["status"] < 400 else "failure"
        record_execution({
            "id": uuid.uuid4().hex, "timestamp": timestamp, "user_id": principal.user_id,
            "method": parsed.method.upper(), "endpoint": parsed.path,
            "query_json": json_for_history(parsed.query),
            "headers_json": json_for_history(parsed.headers),
            "body_json": json_for_history({
                "body": parsed.body,
                "uploads": [{"field": item[0], "filename": item[1], "bytes": len(item[2])}
                            for item in files],
            }),
            "http_status": result["status"], "elapsed_ms": round(elapsed, 2),
            "response_bytes": result["bytes"], "outcome": outcome,
            "error_summary": None,
            "response_json": json_for_history({
                "data": result["data"],
                "headers": result.get("headers", {}),
                "content_type": result.get("content_type", ""),
            }),
        })
        return {**result, "elapsed_ms": round(elapsed, 2)}
    except BackendError as exc:
        elapsed = (time.perf_counter() - started) * 1000
        record_execution({
            "id": uuid.uuid4().hex, "timestamp": timestamp, "user_id": principal.user_id,
            "method": parsed.method.upper(), "endpoint": parsed.path,
            "query_json": json_for_history(parsed.query),
            "headers_json": json_for_history(parsed.headers),
            "body_json": json_for_history({
                "body": parsed.body,
                "uploads": [{"field": item[0], "filename": item[1], "bytes": len(item[2])}
                            for item in files],
            }),
            "http_status": exc.status_code, "elapsed_ms": round(elapsed, 2),
            "response_bytes": 0, "outcome": "failure",
            "error_summary": str(exc)[:300],
            "response_json": json_for_history({"error": str(exc)[:300]}),
        })
        raise HTTPException(exc.status_code, str(exc)) from exc


def record_execution(entry: dict[str, Any]) -> None:
    repository.add_execution(entry)


@app.get("/portal/api/history")
async def get_history(
    limit: int = 100,
    endpoint: str = "",
    date_from: date | None = None,
    date_to: date | None = None,
    status: str = "",
    _: Principal = Depends(current_principal),
):
    if status and status not in {"success", "failure"} and not (
        status.isdigit() and 100 <= int(status) <= 599
    ):
        raise HTTPException(422, "Status must be success, failure, or an HTTP status code")
    return repository.executions(
        limit, endpoint=endpoint,
        date_from=date_from.isoformat() if date_from else "",
        date_to=(date_to + timedelta(days=1)).isoformat() if date_to else "",
        status=status,
    )


@app.get("/portal/api/metrics")
async def metrics(_: Viewer):
    return repository.metrics()


@app.get("/portal/api/history.csv")
async def export_history(_: Viewer):
    output = io.StringIO(newline="")
    columns = ["id", "timestamp", "user_id", "method", "endpoint", "query",
               "headers", "body", "http_status", "elapsed_ms", "response_bytes",
               "outcome", "error_summary", "response"]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for item in repository.executions(500):
        writer.writerow({key: json.dumps(item[key], ensure_ascii=False)
                         if key in {"query", "headers", "body", "response"} else item.get(key, "")
                         for key in columns})
    return Response(
        output.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="portal-history.csv"'},
    )


@app.get("/portal/api/history.xlsx")
async def export_history_excel(_: Viewer):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Executions"
    columns = [
        "id", "timestamp", "user_id", "method", "endpoint", "query", "headers",
        "body", "http_status", "elapsed_ms", "response_bytes", "outcome",
        "error_summary", "response",
    ]
    sheet.append(columns)
    for item in repository.executions(500):
        sheet.append([
            json.dumps(item[key], ensure_ascii=False)
            if key in {"query", "headers", "body", "response"} else item.get(key, "")
            for key in columns
        ])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    output = io.BytesIO()
    workbook.save(output)
    return Response(
        output.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="portal-history.xlsx"'},
    )


@app.get("/portal/api/history/{execution_id}")
async def execution_detail(execution_id: str, _: Principal = Depends(current_principal)):
    entry = repository.execution(execution_id)
    if entry is None:
        raise HTTPException(404, "Execution not found")
    return entry


@app.post("/portal/api/history/{execution_id}/rerun")
async def rerun_execution(execution_id: str, principal: Principal = Depends(current_principal)):
    if principal.role not in {"operator", "admin"}:
        raise HTTPException(403, "Operator role is required")
    saved = repository.execution(execution_id)
    if saved is None:
        raise HTTPException(404, "Execution not found")
    if saved["body"].get("uploads"):
        raise HTTPException(409, "Requests with file uploads cannot be replayed because file contents are not stored")
    try:
        started = time.perf_counter()
        document = await backend.openapi()
        result = await backend.execute(
            method=saved["method"],
            path=saved["endpoint"],
            query=saved["query"],
            headers=saved["headers"],
            body=saved["body"].get("body"),
            files=[],
            openapi=document,
            timeout_seconds=(
                settings.classifier_timeout_seconds
                if saved["endpoint"] in {
                    "/api/run-audit-classifier",
                    "/api/classify-picture",
                    "/api/predict-picture-parameter-ranking",
                }
                else None
            ),
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)
    except BackendError as exc:
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        repository.add_execution({
            "id": uuid.uuid4().hex, "timestamp": utc_now(), "user_id": principal.user_id,
            "method": saved["method"], "endpoint": saved["endpoint"],
            "query_json": json_for_history(saved["query"]),
            "headers_json": json_for_history(saved["headers"]),
            "body_json": json_for_history(saved["body"]),
            "http_status": exc.status_code, "elapsed_ms": elapsed,
            "response_bytes": 0, "outcome": "failure",
            "error_summary": str(exc)[:300],
            "response_json": json_for_history({"error": str(exc)[:300]}),
        })
        raise HTTPException(exc.status_code, str(exc)) from exc
    repository.add_execution({
        "id": uuid.uuid4().hex, "timestamp": utc_now(), "user_id": principal.user_id,
        "method": saved["method"], "endpoint": saved["endpoint"],
        "query_json": json_for_history(saved["query"]),
        "headers_json": json_for_history(saved["headers"]),
        "body_json": json_for_history(saved["body"]),
        "http_status": result["status"], "elapsed_ms": elapsed,
        "response_bytes": result["bytes"],
        "outcome": "success" if result["status"] < 400 else "failure",
        "error_summary": None,
        "response_json": json_for_history({
            "data": result["data"], "headers": result.get("headers", {}),
            "content_type": result.get("content_type", ""),
        }),
    })
    return {**result, "elapsed_ms": elapsed}


@app.post("/portal/api/tests")
async def start_tests(principal: Admin, target: str = "all"):
    if target not in TEST_TARGETS:
        raise HTTPException(422, "Unknown fixed API test target")
    try:
        return await test_runner.start(principal.user_id, target)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/portal/api/tests")
async def test_history(_: Admin):
    return repository.test_runs()


@app.get("/portal/api/tests/{run_id}")
async def test_status(run_id: str, _: Admin):
    run = repository.test_run(run_id)
    if run is None:
        raise HTTPException(404, "Test run not found")
    return run


@app.get("/portal/api/reports/{filename}")
async def report_download(filename: str, _: Admin):
    allowed = {
        "api_test_report.html": ROOT / "api_testing" / "reports" / "api_test_report.html",
        "api_test_report.xlsx": ROOT / "api_testing" / "reports" / "api_test_report.xlsx",
        "api_test_results.json": ROOT / "api_testing" / "reports" / "api_test_results.json",
        "performance_latest.html": ROOT / "api_testing" / "reports" / "performance_latest.html",
        "performance_latest.xlsx": ROOT / "api_testing" / "reports" / "performance_latest.xlsx",
    }
    if filename not in allowed:
        raise HTTPException(404, "Report not found")
    path = allowed[filename]
    if not path.is_file():
        raise HTTPException(404, "Report has not been generated")
    return FileResponse(path, filename=filename)
