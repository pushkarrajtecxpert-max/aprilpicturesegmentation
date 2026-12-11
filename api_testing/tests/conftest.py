from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from JSCPictures import atr_audit_compare_api as api


def atr_csv(records: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    columns = [
        "JSCName", "DomainName", "ParameterName", "AuditMonth", "AuditCycle",
        "Zone", "audit_photo1", "atr_photo1",
    ]
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8")


def rating_csv() -> bytes:
    return (
        "FileName,PredictedClass,Confidence\n"
        "audit.jpg,Good,95.0\n"
        "atr.jpg,Bad,88.0\n"
    ).encode("utf-8")


def master_csv() -> str:
    return (
        "Parameter_Name,Rating_Name,Customized_Name,Observation_Type,Normalized_scoring\n"
        "Cleanliness,Good,,Positive,0.9\n"
        "Cleanliness,Bad,,Negative,0.1\n"
    )


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    records = [{
        "RecordId": "record-1",
        "JSCName": "JSC A",
        "DomainName": "Washroom",
        "ParameterName": "Cleanliness",
        "AuditMonth": "Jan-2026",
        "AuditCycle": "1",
        "Zone": "North",
        "audit_photo1": "https://images.example.test/audit.jpg",
        "atr_photo1": "https://images.example.test/atr.jpg",
    }]
    ratings = {
        "audit.jpg": {"FileName": "audit.jpg", "PredictedClass": "Good", "Confidence": "95.0"},
        "atr.jpg": {"FileName": "atr.jpg", "PredictedClass": "Bad", "Confidence": "88.0"},
    }

    monkeypatch.setattr(api, "ACTIVE_RECORDS", records)
    monkeypatch.setattr(api, "ACTIVE_RATINGS", ratings)
    monkeypatch.setattr(api, "RATINGS_CSV", "")
    monkeypatch.setattr(api, "CLASSIFIER_SCRIPT", tmp_path / "classifier.py")
    monkeypatch.setattr(api, "PARAMETER_PREDICTION_SCRIPT", tmp_path / "parameter_predictor.py")
    monkeypatch.setattr(api, "PARAMETER_RANKING_SCRIPT", tmp_path / "ranking_predictor.py")
    monkeypatch.setattr(api, "PT_LIST_CSV", str(tmp_path / "models.csv"))
    monkeypatch.setattr(api, "CLASSIFIER_LOG_DIR", tmp_path / "classifier_logs")
    (tmp_path / "classifier.py").write_text("# mocked classifier entry point\n", encoding="utf-8")
    (tmp_path / "parameter_predictor.py").write_text("# mocked parameter predictor\n", encoding="utf-8")
    (tmp_path / "ranking_predictor.py").write_text("# mocked ranking predictor\n", encoding="utf-8")
    (tmp_path / "models.csv").write_text("FullName,Run Model\n", encoding="utf-8")

    master_path = tmp_path / "rating_master.csv"
    master_path.write_text(master_csv(), encoding="utf-8")
    monkeypatch.setattr(api, "RATING_MASTER_CSV", master_path)
    monkeypatch.setattr(api, "PARAMETER_RANKING_MASTER_CSV", master_path)
    api.load_ratings.cache_clear()
    api.load_rating_master.cache_clear()

    with TestClient(api.app) as client:
        yield client

    api.load_ratings.cache_clear()
    api.load_rating_master.cache_clear()


@pytest.fixture
def api_request(api_client: TestClient, request: pytest.FixtureRequest):
    def send(method: str, url: str, **kwargs: Any):
        started = time.perf_counter()
        try:
            response = api_client.request(method, url, **kwargs)
        except Exception as exc:
            calls = getattr(request.node, "api_calls", [])
            calls.append({
                "method": method.upper(),
                "url": url,
                "status_code": None,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "error": str(exc),
            })
            request.node.api_calls = calls
            raise
        calls = getattr(request.node, "api_calls", [])
        detail = ""
        if response.status_code >= 400 and response.headers.get("content-type", "").startswith("application/json"):
            detail = response.json().get("detail", "")
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
        calls.append({
            "method": method.upper(),
            "url": url,
            "status_code": response.status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "error": detail,
        })
        request.node.api_calls = calls
        return response

    return send
