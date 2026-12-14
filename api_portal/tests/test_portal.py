from __future__ import annotations

import asyncio
import io
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from api_portal.backend import main
from api_portal.backend import auth
from api_portal.backend.auth import Principal, current_principal, principal_from_request
from api_portal.backend.backend_client import BackendClient, BackendError
from api_portal.backend.config import settings
from api_portal.backend.repository import SQLitePortalRepository
from api_portal.backend.security import json_for_history, redact
from api_portal.backend.test_runner import parse_pytest_summary


@pytest.fixture
def client(tmp_path, monkeypatch):
    repo = SQLitePortalRepository(tmp_path / "portal.sqlite3")
    monkeypatch.setattr(main, "repository", repo)
    async def principal():
        return Principal("synthetic-admin", "admin")
    main.app.dependency_overrides[current_principal] = principal
    with TestClient(main.app) as test_client:
        yield test_client, repo
    main.app.dependency_overrides.clear()


BUSINESS_ROUTES = {
    "/": {"get": {"summary": "Business API home"}},
    "/api/atr-audit-comparison": {"get": {}},
    "/api/classifier-logs/{filename}": {"get": {}},
    "/api/classify-picture": {"post": {}},
    "/api/filters": {"get": {}},
    "/api/load-atr-csv": {"post": {}},
    "/api/load-ratings-csv": {"post": {}},
    "/api/predict-picture-parameter-ranking": {"post": {}},
    "/api/run-audit-classifier": {"post": {}},
}


def test_missing_proxy_identity_configuration_fails_closed():
    config = replace(settings, identity_header="", role_header="", viewer_role="")
    from fastapi import HTTPException
    from starlette.requests import Request
    request = Request({"type": "http", "headers": []})
    with pytest.raises(HTTPException) as error:
        principal_from_request(request, config)
    assert error.value.status_code == 503


def test_configured_identity_and_role_are_taken_only_from_named_headers():
    config = replace(settings, identity_header="x-gateway-user", role_header="x-gateway-role",
                     viewer_role="read", operator_role="write", admin_role="manage")
    from starlette.requests import Request
    request = Request({"type": "http", "headers": [
        (b"x-gateway-user", b"person@example.test"), (b"x-gateway-role", b"write")
    ]})
    assert principal_from_request(request, config) == Principal("person@example.test", "operator")


def test_unknown_proxy_role_is_rejected():
    config = replace(settings, identity_header="x-gateway-user", role_header="x-gateway-role",
                     viewer_role="read", operator_role="write", admin_role="manage")
    from fastapi import HTTPException
    from starlette.requests import Request
    request = Request({"type": "http", "headers": [
        (b"x-gateway-user", b"person"), (b"x-gateway-role", b"owner")
    ]})
    with pytest.raises(HTTPException) as error:
        principal_from_request(request, config)
    assert error.value.status_code == 403


def test_api_routes_require_proxy_identity_without_test_override():
    main.app.dependency_overrides.clear()
    with TestClient(main.app) as test_client:
        response = test_client.get("/portal/api/me")
    assert response.status_code == 503


def test_authenticated_multipart_route_does_not_consume_form_as_identity_settings(monkeypatch):
    previous_overrides = dict(main.app.dependency_overrides)
    main.app.dependency_overrides.clear()
    monkeypatch.setattr(auth, "settings", replace(
        settings, identity_header="x-gateway-user", role_header="x-gateway-role",
        viewer_role="read", operator_role="write", admin_role="manage",
    ))
    try:
        with TestClient(main.app) as test_client:
            response = test_client.post(
                "/portal/api/execute",
                headers={"x-gateway-user": "smoke-test", "x-gateway-role": "manage"},
                data={"spec": "{}"},
            )
    finally:
        main.app.dependency_overrides.update(previous_overrides)
    assert response.status_code == 400


def test_health_and_same_origin_portal_assets_are_served():
    with TestClient(main.app) as test_client:
        assert test_client.get("/healthz").json() == {"status": "ok"}
        page = test_client.get("/portal")
        script = test_client.get("/portal/assets/portal.js")
    assert page.status_code == 200 and "API Portal" in page.text
    assert script.status_code == 200 and "executeApi" in script.text


def test_viewer_cannot_execute_backend_operations(tmp_path):
    from fastapi import HTTPException
    async def viewer():
        return Principal("synthetic-viewer", "viewer")
    main.app.dependency_overrides[current_principal] = viewer
    with TestClient(main.app) as test_client:
        response = test_client.post("/portal/api/execute", data={"spec": "{}"})
    main.app.dependency_overrides.clear()
    assert response.status_code == 403


def test_cross_origin_state_change_is_rejected(client):
    test_client, _ = client
    response = test_client.post("/portal/api/tests", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_discovery_lists_all_nine_business_routes(client, monkeypatch):
    test_client, _ = client
    async def openapi():
        return {"info": {"title": "ATR"}, "paths": BUSINESS_ROUTES}
    monkeypatch.setattr(main.backend, "openapi", openapi)
    response = test_client.get("/portal/api/openapi")
    assert response.status_code == 200
    result = response.json()
    assert len(result["operations"]) == 9
    assert {item["path"] for item in result["operations"]} == set(BUSINESS_ROUTES)


def test_existing_business_api_exposes_the_nine_expected_operations():
    from JSCPictures.atr_audit_compare_api import app as business_app
    document = business_app.openapi()
    operations = BackendClient.operations(document)
    assert len(operations) == 9
    assert {(item["method"], item["path"]) for item in operations} == {
        ("GET", "/"), ("GET", "/api/atr-audit-comparison"),
        ("GET", "/api/classifier-logs/{filename}"), ("POST", "/api/classify-picture"),
        ("GET", "/api/filters"), ("POST", "/api/load-atr-csv"),
        ("POST", "/api/load-ratings-csv"),
        ("POST", "/api/predict-picture-parameter-ranking"),
        ("POST", "/api/run-audit-classifier"),
    }


def test_execute_persists_redacted_metadata_and_never_file_bytes(client, monkeypatch):
    test_client, repo = client
    async def openapi():
        return {"paths": {"/api/load-atr-csv": {"post": {}}}}
    async def execute(**kwargs):
        assert kwargs["files"][0][0] == "file"
        assert kwargs["files"][0][2] == b"private,csv"
        assert kwargs["body"] == {"api_key": "hidden"}
        return {"status": 200, "content_type": "application/json",
                "bytes": 24, "data": {"records_loaded": 1}}
    monkeypatch.setattr(main.backend, "openapi", openapi)
    monkeypatch.setattr(main.backend, "execute", execute)
    spec = {"method": "POST", "path": "/api/load-atr-csv",
            "headers": {"Authorization": "Bearer do-not-store"}, "body": {"api_key": "hidden"}}
    response = test_client.post("/portal/api/execute", data={"spec": json.dumps(spec)},
                                files={"file": ("safe.csv", b"private,csv", "text/csv")})
    assert response.status_code == 200
    row = repo.executions()[0]
    assert "private,csv" not in json.dumps(row)
    assert "do-not-store" not in json.dumps(row)
    assert "hidden" not in json.dumps(row)
    assert row["body"]["uploads"][0]["bytes"] == len(b"private,csv")


def test_openapi_discovery_failure_is_recorded_in_execution_history(client, monkeypatch):
    test_client, repo = client
    async def openapi():
        raise BackendError("Backend OpenAPI discovery failed", 502)
    monkeypatch.setattr(main.backend, "openapi", openapi)
    response = test_client.post("/portal/api/execute", data={"spec": json.dumps({
        "method": "GET", "path": "/api/filters",
    })})
    assert response.status_code == 502
    rows = repo.executions()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "failure"
    assert rows[0]["endpoint"] == "/api/filters"


def test_unlisted_backend_operations_are_rejected_without_network():
    config = replace(settings, backend_origins=("http://127.0.0.1:8010",),
                     backend_base_url="http://127.0.0.1:8010")
    client = BackendClient(config)
    async def run():
        with pytest.raises(BackendError) as error:
            await client.execute(method="GET", path="https://attacker.example/",
                                 query={}, headers={}, body=None, files=[],
                                 openapi={"paths": {"/api/filters": {"get": {}}}})
        assert error.value.status_code == 404
        with pytest.raises(BackendError):
            await client.execute(method="GET", path="/other", query={}, headers={},
                                 body=None, files=[],
                                 openapi={"paths": {"/api/filters": {"get": {}}}})
    asyncio.run(run())


def test_path_template_matches_only_single_route_segment():
    assert BackendClient._path_matches("/api/classifier-logs/{filename}",
                                       "/api/classifier-logs/a_atr_classifications.csv")
    assert not BackendClient._path_matches("/api/classifier-logs/{filename}",
                                           "/api/classifier-logs/nested/file.csv")
    assert not BackendClient._path_matches("/api/classifier-logs/{filename}",
                                           "/api/classifier-logs/../openapi.json")
    assert not BackendClient._path_matches("/api/classifier-logs/{filename}",
                                           "/api/classifier-logs/%2e%2e")


def test_backend_redirects_are_not_followed(monkeypatch):
    import httpx
    config = replace(settings, backend_origins=("http://127.0.0.1:8010",),
                     backend_base_url="http://127.0.0.1:8010")
    requested = []
    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://outside.example/steal"})
    original = httpx.AsyncClient
    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return original(*args, **kwargs)
    monkeypatch.setattr("api_portal.backend.backend_client.httpx.AsyncClient", mock_client)
    async def run():
        with pytest.raises(BackendError, match="redirect"):
            await BackendClient(config).execute(
                method="GET", path="/api/filters", query={}, headers={}, body=None,
                files=[], openapi={"paths": {"/api/filters": {"get": {}}}},
            )
    asyncio.run(run())
    assert requested == ["http://127.0.0.1:8010/api/filters"]


def test_redaction_is_recursive_and_exports_have_no_raw_credentials():
    assert redact({"password": "unseen", "inner": {"Authorization": "secret"}}) == {
        "password": "[REDACTED]", "inner": {"Authorization": "[REDACTED]"}
    }
    encoded = json_for_history({"access_token": "private", "safe": "ok"})
    assert "private" not in encoded and "ok" in encoded
    signed_url = json_for_history({"photo": "https://images.example.test/photo.jpg?sv=1&sig=private"})
    assert "private" not in signed_url
    assert "[REDACTED_QUERY]" in signed_url


def test_large_history_payload_remains_valid_bounded_json():
    encoded = json_for_history({"large": ["x" * 4000] * 10})
    assert len(encoded) < 12_100
    assert json.loads(encoded)["_truncated"] is True


def _execution_entry(execution_id, timestamp, endpoint="/api/filters", status=200, body=None):
    return {
        "id": execution_id, "timestamp": timestamp, "user_id": "test-user",
        "method": "GET", "endpoint": endpoint, "query_json": "{}",
        "headers_json": "{}", "body_json": json.dumps(body or {}),
        "http_status": status, "elapsed_ms": 12.5, "response_bytes": 4,
        "outcome": "success" if status < 400 else "failure", "error_summary": None,
        "response_json": json.dumps({"data": {"ok": True}}),
    }


def test_history_filters_and_details_preserve_response_metadata(client):
    test_client, repo = client
    repo.add_execution(_execution_entry("a", "2025-03-01T10:00:00+00:00"))
    repo.add_execution(_execution_entry("b", "2025-03-02T10:00:00+00:00", "/api/filters", 500))
    repo.add_execution(_execution_entry("c", "2025-03-02T10:00:00+00:00", "/api/other", 200))

    response = test_client.get(
        "/portal/api/history",
        params={"endpoint": "/api/filters", "date_from": "2025-03-02",
                "date_to": "2025-03-02", "status": "failure"},
    )
    assert response.status_code == 200
    assert [row["id"] for row in response.json()] == ["b"]
    detail = test_client.get("/portal/api/history/b")
    assert detail.status_code == 200
    assert detail.json()["response"] == {"data": {"ok": True}}


def test_history_rejects_malformed_status_filter(client):
    test_client, _ = client
    response = test_client.get("/portal/api/history", params={"status": "not-a-status"})
    assert response.status_code == 422


def test_history_exports_valid_xlsx_and_csv(client):
    test_client, repo = client
    repo.add_execution(_execution_entry("export-1", "2025-03-01T10:00:00+00:00"))
    csv_response = test_client.get("/portal/api/history.csv")
    excel_response = test_client.get("/portal/api/history.xlsx")
    assert csv_response.status_code == 200
    assert "export-1" in csv_response.text
    assert excel_response.status_code == 200
    from openpyxl import load_workbook
    workbook = load_workbook(io.BytesIO(excel_response.content), read_only=True)
    assert workbook.active["A2"].value == "export-1"


def test_rerun_rejects_file_upload_history_without_network(client, monkeypatch):
    test_client, repo = client
    repo.add_execution(_execution_entry(
        "uploaded", "2025-03-01T10:00:00+00:00",
        endpoint="/api/load-atr-csv", body={"uploads": [{"field": "file", "bytes": 12}]},
    ))
    async def execute(**kwargs):
        raise AssertionError("upload histories must not be replayed")
    monkeypatch.setattr(main.backend, "execute", execute)
    response = test_client.post("/portal/api/history/uploaded/rerun")
    assert response.status_code == 409


def test_rerun_replays_only_metadata_and_records_the_result(client, monkeypatch):
    test_client, repo = client
    repo.add_execution(_execution_entry(
        "replay-me", "2025-03-01T10:00:00+00:00", body={"body": {"jsc": "JSC A"}},
    ))
    async def openapi():
        return {"paths": {"/api/filters": {"get": {}}}}
    async def execute(**kwargs):
        assert kwargs["files"] == []
        assert kwargs["body"] == {"jsc": "JSC A"}
        return {"status": 200, "content_type": "application/json", "headers": {},
                "bytes": 11, "data": {"ok": True}}
    monkeypatch.setattr(main.backend, "openapi", openapi)
    monkeypatch.setattr(main.backend, "execute", execute)
    response = test_client.post("/portal/api/history/replay-me/rerun")
    assert response.status_code == 200
    assert len(repo.executions()) == 2
    assert repo.executions()[0]["response"] == {
        "data": {"ok": True}, "headers": {}, "content_type": "application/json"
    }


def test_test_runner_accepts_only_fixed_targets(client, monkeypatch):
    test_client, _ = client
    calls = []
    class Runner:
        async def start(self, user_id, target):
            calls.append((user_id, target))
            return {"id": "test-run", "status": "running"}
        async def shutdown(self):
            return None
    monkeypatch.setattr(main, "test_runner", Runner())
    allowed = test_client.post("/portal/api/tests", params={"target": "picture-success"})
    rejected = test_client.post("/portal/api/tests", params={"target": "arbitrary command"})
    assert allowed.status_code == 200
    assert calls == [("synthetic-admin", "picture-success")]
    assert rejected.status_code == 422


def test_test_runner_parses_pytest_warnings_and_errors():
    assert parse_pytest_summary("3 passed, 1 warning in 0.25s") == (3, 0, 0)
    assert parse_pytest_summary("2 passed, 1 error, 1 skipped in 1.5s") == (2, 1, 1)


def test_portal_ui_has_working_controls_for_requested_flows(client):
    test_client, _ = client
    page = test_client.get("/portal").text
    script = test_client.get("/portal/assets/portal.js").text
    for control in (
        "load-atr-csv", "load-ratings-csv", "run-classifier", "classify-picture",
        "compare", "format-response", "copy-response", "download-response",
        "filter-history", "rerun-execution", "refresh-analytics", "reset-request",
    ):
        assert f'id="{control}"' in page
    assert "Predict parameter &amp; ranking" in page
    assert '"/api/predict-picture-parameter-ranking"' in script
    assert "param: query.parameter" in script
    assert "predicted_parameter" in script
