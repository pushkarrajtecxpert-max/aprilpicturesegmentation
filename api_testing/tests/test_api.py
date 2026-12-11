from __future__ import annotations

import asyncio
import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from JSCPictures import atr_audit_compare_api as api
from api_testing.inventory import build_safe_test_cases
from api_testing.tests.conftest import atr_csv, rating_csv


VALID_JPEG = b"\xff\xd8\xff" + b"synthetic-image"
VALID_PNG = b"\x89PNG\r\n\x1a\n" + b"synthetic-image"
VALID_WEBP = b"RIFF" + (8).to_bytes(4, "little") + b"WEBP" + b"synthetic-image"


def prediction_csv(output_root: str | Path, class_name: str = "Good") -> None:
    output = Path(output_root) / "audit_all_yolo_predictions.csv"
    output.write_text(
        "JSC,FileName,RelativePath,Parameter,PredictedClass,Confidence\n"
        f"JSC A,input.jpg,Washroom/Cleanliness/input.jpg,Cleanliness_model,{class_name},96.5\n",
        encoding="utf-8",
    )


def valid_jpeg() -> bytes:
    from PIL import Image

    image = Image.new("RGB", (4, 4), color=(100, 120, 140))
    output = BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


def test_root_returns_browser_page(api_request):
    response = api_request("GET", "/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ATR / Audit photo comparison" in response.text


def test_openapi_discovers_all_documented_routes(api_request):
    response = api_request("GET", "/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert set(paths) == {
        "/", "/api/load-atr-csv", "/api/load-ratings-csv",
        "/api/run-audit-classifier", "/api/classifier-logs/{filename}",
        "/api/filters", "/api/atr-audit-comparison", "/api/classify-picture",
        "/api/predict-picture-parameter-ranking",
    }


@pytest.mark.parametrize(
    "case",
    build_safe_test_cases(),
    ids=lambda case: f"{case['method']}-{case['path']}",
)
def test_generated_openapi_safe_probes(api_request, case):
    response = api_request(case["method"], case["path"])

    assert response.status_code == case["expected_status"], case["reason"]


def test_load_atr_csv_success(api_request):
    response = api_request(
        "POST",
        "/api/load-atr-csv",
        files={"file": ("sample.csv", atr_csv([{
            "JSCName": "JSC B", "DomainName": "Kitchen", "ParameterName": "Sink",
            "AuditMonth": "Feb-2026", "AuditCycle": "2", "Zone": "East",
            "audit_photo1": "", "atr_photo1": "",
        }]), "text/csv")},
    )

    assert response.status_code == 200
    assert response.json() == {"filename": "sample.csv", "records_loaded": 1}
    assert api.ACTIVE_RECORDS[0]["JSCName"] == "JSC B"


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("records.txt", b"data", 400),
        ("empty.csv", b"", 400),
        ("missing-columns.csv", b"JSCName,DomainName\nA,B\n", 400),
    ],
)
def test_load_atr_csv_rejects_invalid_files(api_request, filename, content, expected_status):
    response = api_request(
        "POST",
        "/api/load-atr-csv",
        files={"file": (filename, content, "text/csv")},
    )

    assert response.status_code == expected_status
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize(
    ("endpoint", "filename", "maximum"),
    [
        (api.load_atr_csv, "large.csv", 50 * 1024 * 1024),
        (api.load_ratings_csv, "large.csv", 100 * 1024 * 1024),
    ],
)
def test_csv_upload_size_limits_without_allocating_large_payload(endpoint, filename, maximum):
    class OversizedPayload:
        def __len__(self):
            return maximum + 1

    class FakeUpload:
        def __init__(self):
            self.filename = filename

        async def read(self):
            return OversizedPayload()

    with pytest.raises(HTTPException) as error:
        asyncio.run(endpoint(FakeUpload()))

    assert error.value.status_code == 413


def test_load_ratings_csv_success(api_request):
    response = api_request(
        "POST",
        "/api/load-ratings-csv",
        files={"file": ("ratings.csv", rating_csv(), "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["pictures_with_ratings"] == 4
    assert api.ACTIVE_RATINGS["audit.jpg"]["PredictedClass"] == "Good"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("ratings.txt", b"FileName,PredictedClass\nimage.jpg,Good\n"),
        ("empty.csv", b""),
        ("no-filename.csv", b"PredictedClass,Confidence\nGood,95\n"),
    ],
)
def test_load_ratings_csv_rejects_invalid_files(api_request, filename, content):
    response = api_request(
        "POST",
        "/api/load-ratings-csv",
        files={"file": (filename, content, "text/csv")},
    )

    assert response.status_code == 400
    assert isinstance(response.json()["detail"], str)


def test_run_classifier_requires_jsc(api_request):
    response = api_request("POST", "/api/run-audit-classifier")

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_run_classifier_returns_404_for_unknown_jsc(api_request):
    response = api_request("POST", "/api/run-audit-classifier", params={"jsc": "unknown"})

    assert response.status_code == 404


def test_run_classifier_rejects_missing_script(api_request, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "CLASSIFIER_SCRIPT", tmp_path / "missing.py")

    response = api_request("POST", "/api/run-audit-classifier", params={"jsc": "JSC A"})

    assert response.status_code == 500
    assert "Classifier script not found" in response.json()["detail"]


def test_run_classifier_success_mocks_download_and_subprocess(api_request, monkeypatch):
    api.ACTIVE_RECORDS[0]["atr_photo1"] = "https://sample.blob.core.windows.net/photos/atr.jpg"

    class FakeResponse:
        headers = SimpleNamespace(get_content_type=lambda: "image/jpeg")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _limit):
            return VALID_JPEG

    monkeypatch.setattr(api, "urlopen", lambda *_args, **_kwargs: FakeResponse())

    def fake_run(_command, env, **_kwargs):
        prediction_csv(env["OUTPUT_ROOT"])
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    response = api_request("POST", "/api/run-audit-classifier", params={"jsc": "JSC A"})

    assert response.status_code == 200
    body = response.json()
    assert body["atr_images_downloaded"] == 1
    assert body["pictures_with_ratings"] >= 1
    assert (api.CLASSIFIER_LOG_DIR / body["log_file"]).is_file()


def test_run_classifier_reports_missing_model_failure(api_request, monkeypatch):
    api.ACTIVE_RECORDS[0]["atr_photo1"] = "https://sample.blob.core.windows.net/photos/atr.jpg"

    class FakeResponse:
        headers = SimpleNamespace(get_content_type=lambda: "image/jpeg")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _limit):
            return VALID_JPEG

    monkeypatch.setattr(api, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    monkeypatch.setattr(
        api.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stderr="No models loaded. Check the model list.", stdout=""
        ),
    )

    response = api_request("POST", "/api/run-audit-classifier", params={"jsc": "JSC A"})

    assert response.status_code == 500
    assert "No models loaded" in response.json()["detail"]


def test_classifier_log_download_and_filename_validation(api_request):
    api.CLASSIFIER_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_name = "20261123_JSC_A_atr_classifications.csv"
    (api.CLASSIFIER_LOG_DIR / log_name).write_text("FileName,PredictedClass\n", encoding="utf-8")

    response = api_request("GET", f"/api/classifier-logs/{log_name}")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]

    traversal = api_request("GET", "/api/classifier-logs/%2E%2E%2Fsecret.csv")
    assert traversal.status_code in {400, 404}

    missing = api_request(
        "GET", "/api/classifier-logs/20261123_missing_atr_classifications.csv"
    )
    assert missing.status_code == 404


def test_filters_return_jsc_domain_parameter_and_cycle_lists(api_request):
    response = api_request("GET", "/api/filters", params={"jsc": "JSC A", "domain": "Washroom"})

    assert response.status_code == 200
    body = response.json()
    assert body["jscs"] == ["JSC A"]
    assert body["domains"] == ["Washroom"]
    assert body["parameters"] == ["Cleanliness"]
    assert body["audit_cycles"] == ["1"]


def test_comparison_requires_jsc_domain_and_parameter(api_request):
    response = api_request("GET", "/api/atr-audit-comparison")

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_comparison_returns_audit_atr_status_and_positive_recommendation(api_request):
    api.ACTIVE_RATINGS["atr.jpg"]["PredictedClass"] = "Good"

    response = api_request(
        "GET",
        "/api/atr-audit-comparison",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["items"][0]["audit_photos"][0]["is_positive"] is True
    assert body["items"][0]["atr_photos"][0]["is_positive"] is True
    assert body["items"][0]["audit_status"] == "positive"
    assert body["items"][0]["atr_status"] == "positive"
    assert body["positive_candidates_found"] == 1
    assert len(body["top_3_recommendations"]) == 1


def test_picture_classification_requires_jsc_domain_parameter(api_request):
    response = api_request(
        "POST",
        "/api/classify-picture",
        files={"picture": ("input.jpg", VALID_JPEG, "image/jpeg")},
    )

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("input.gif", b"GIF89a", 400),
        ("not-really.jpg", b"not an image", 400),
        ("mismatched.png", VALID_JPEG, 400),
    ],
)
def test_picture_classification_rejects_invalid_image_format(
    api_request, filename, content, expected_status
):
    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == expected_status


def test_picture_classification_enforces_upload_limit(api_request):
    too_large = VALID_JPEG + b"x" * (25 * 1024 * 1024)
    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": ("large.jpg", too_large, "image/jpeg")},
    )

    assert response.status_code == 413


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("valid.jpg", VALID_JPEG),
        ("valid.png", VALID_PNG),
        ("valid.webp", VALID_WEBP),
    ],
)
def test_picture_classification_success_reports_predictions_and_linked_photos(
    api_request, monkeypatch, filename, content
):
    def fake_run(_command, env, **_kwargs):
        prediction_csv(env["OUTPUT_ROOT"], "Good")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["is_positive"] is True
    assert body["predictions"][0]["status"] == "positive"
    assert body["items"][0]["audit_photos"][0]["is_positive"] is True
    assert body["items"][0]["atr_photos"][0]["is_positive"] is False


def test_picture_classification_reports_missing_script(api_request, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "CLASSIFIER_SCRIPT", tmp_path / "missing.py")

    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": ("input.jpg", VALID_JPEG, "image/jpeg")},
    )

    assert response.status_code == 500
    assert "Classifier script not found" in response.json()["detail"]


def test_picture_classification_reports_missing_model_failure(api_request, monkeypatch):
    monkeypatch.setattr(
        api.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stderr="No models loaded. Check the model list.", stdout=""
        ),
    )

    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "JSC A", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": ("input.jpg", VALID_JPEG, "image/jpeg")},
    )

    assert response.status_code == 500
    assert "No models loaded" in response.json()["detail"]


def test_picture_classification_reports_missing_records(api_request):
    response = api_request(
        "POST",
        "/api/classify-picture",
        params={"jsc": "unknown", "domain": "Washroom", "parameter": "Cleanliness"},
        files={"picture": ("input.jpg", VALID_JPEG, "image/jpeg")},
    )

    assert response.status_code == 404


def test_parameter_ranking_api_requires_all_four_inputs(api_request):
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("input.txt", valid_jpeg(), 400),
        ("input.jpg", b"\xff\xd8\xffnot-an-image", 400),
    ],
)
def test_parameter_ranking_api_validates_image(
    api_request, filename, content, expected_status
):
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": (filename, content, "image/jpeg")},
    )
    assert response.status_code == expected_status


def test_parameter_ranking_api_enforces_upload_limit(api_request):
    oversized = valid_jpeg() + b"x" * (25 * 1024 * 1024)
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("large.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("class_name", "expected_status", "expected_positive", "expected_negative"),
    [
        ("Good", "positive", True, False),
        ("Bad", "negative", False, True),
    ],
)
def test_parameter_ranking_api_runs_both_scripts_and_maps_result(
    api_request, monkeypatch, class_name, expected_status, expected_positive, expected_negative
):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == str(api.PARAMETER_PREDICTION_SCRIPT):
            return subprocess.CompletedProcess(
                command, 0,
                stdout='loading models\nPORTAL_PREDICTION_JSON:'
                + json.dumps([{"parameter": "Cleanliness", "parameter_confidence": 0.91}]),
                stderr="",
            )
        input_path = (
            Path(kwargs["env"]["IMAGE_DIR"]) / "JSC A" / "Washroom"
            / "Cleanliness" / "input.jpg"
        )
        assert input_path.is_file()
        output_root = Path(kwargs["env"]["OUTPUT_ROOT"])
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "audit_all_yolo_predictions.csv").write_text(
            "JSC,FileName,RelativePath,Parameter,PredictedClass,Confidence\n"
            f"JSC A,input.jpg,JSC A/Washroom/Cleanliness/input.jpg,"
            f"Cleanliness_model,{class_name},96.5\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_parameter"] == "Cleanliness"
    assert result["parameter_matches_requested"] is True
    assert result["ranking_status"] == expected_status
    assert result["is_positive"] is expected_positive
    assert result["is_negative"] is expected_negative
    assert result["ranking_predictions"][0]["confidence"] == 96.5
    assert len(calls) == 2
    assert calls[0][0][1] == str(api.PARAMETER_PREDICTION_SCRIPT)
    assert "--portal-predict" in calls[0][0]
    assert calls[1][0] == [api.sys.executable, str(api.PARAMETER_RANKING_SCRIPT)]
    assert calls[1][1]["env"]["JSC_FILTER"] == "JSC A"


@pytest.mark.parametrize(
    ("attribute", "expected_detail"),
    [
        ("PARAMETER_PREDICTION_SCRIPT", "Parameter prediction script"),
        ("PARAMETER_RANKING_SCRIPT", "Ranking prediction script"),
        ("PT_LIST_CSV", "Ranking model list"),
    ],
)
def test_parameter_ranking_api_reports_missing_dependencies(
    api_request, monkeypatch, tmp_path, attribute, expected_detail
):
    missing = tmp_path / "missing"
    monkeypatch.setattr(api, attribute, str(missing) if attribute == "PT_LIST_CSV" else missing)
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 500
    assert expected_detail in response.json()["detail"]


def test_parameter_ranking_api_reports_malformed_parameter_output(api_request, monkeypatch):
    monkeypatch.setattr(
        api.subprocess, "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 0, "not json", ""),
    )
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 502


def test_parameter_ranking_api_reports_prediction_timeout(api_request, monkeypatch):
    def timeout(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, timeout=1)

    monkeypatch.setattr(api.subprocess, "run", timeout)
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 504


def test_parameter_ranking_api_reports_missing_model_weights(api_request, monkeypatch):
    def missing_weights(command, **_kwargs):
        return subprocess.CompletedProcess(command, 1, "", "Model weights not found")

    monkeypatch.setattr(api.subprocess, "run", missing_weights)
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 500
    assert "Model weights not found" in response.json()["detail"]


def test_parameter_ranking_api_reports_missing_ranking_map(api_request, monkeypatch):
    monkeypatch.setattr(
        api, "PARAMETER_RANKING_MASTER_CSV", Path("missing-positive-negative-ranking.csv")
    )
    response = api_request(
        "POST",
        "/api/predict-picture-parameter-ranking",
        data={"jsc": "JSC A", "domain": "Washroom", "param": "Cleanliness"},
        files={"picture": ("input.jpg", valid_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 500
    assert "ranking map" in response.json()["detail"]


def test_data_source_errors_return_http_500(api_request, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ACTIVE_RECORDS", None)
    monkeypatch.setattr(api, "ATR_CSV", tmp_path / "missing.csv")

    response = api_request("GET", "/api/filters")

    assert response.status_code == 500
    assert "ATR CSV not found" in response.json()["detail"]


def test_unexpected_data_errors_are_server_errors(monkeypatch):
    monkeypatch.setattr(api, "load_records", lambda: (_ for _ in ()).throw(RuntimeError("synthetic error")))
    with TestClient(api.app, raise_server_exceptions=False) as client:
        response = client.get("/api/filters")

    assert response.status_code == 500
    assert response.text


def test_upload_endpoints_use_multipart_request_contract(api_request):
    schema = api_request("GET", "/openapi.json").json()

    for path in (
        "/api/load-atr-csv", "/api/load-ratings-csv", "/api/classify-picture",
        "/api/predict-picture-parameter-ranking",
    ):
        operation = schema["paths"][path]["post"]
        assert "multipart/form-data" in operation["requestBody"]["content"]


def test_no_sql_integration_is_configured(api_client):
    schema = api_client.get("/openapi.json").json()

    assert not any("sql" in path.lower() or "database" in path.lower() for path in schema["paths"])
