from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from toilet_audit_service import main


def make_image_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (32, 32), color="white").save(output, format="PNG")
    return output.getvalue()


def fake_ready(monkeypatch):
    monkeypatch.setattr(
        main.inference.__class__,
        "ready",
        property(lambda _self: True),
    )
    monkeypatch.setattr(
        main.inference,
        "predict",
        lambda *args, **kwargs: {
            "predicted_parameter": "WC Cleanliness",
            "confidence": 0.91,
            "predicted_rating": "Clean",
            "rating_confidence": 0.88,
            "predicted_parameters_top3": [
                {
                    "parameter": "WC Cleanliness",
                    "confidence": 0.91,
                    "section": "Hygiene Care",
                    "category": "Sanitary Hygiene",
                    "domain": "Cleanliness & Hygiene",
                }
            ],
            "detected_objects_top3": ["WC Cleanliness"],
        },
    )


def test_health_and_model_endpoints(monkeypatch):
    fake_ready(monkeypatch)
    with TestClient(main.app) as client:
        health = client.get("/health")
        model = client.get("/model")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert model.status_code == 200


def test_predict_and_confirm_separate_predicted_confirmed_values(monkeypatch):
    fake_ready(monkeypatch)
    monkeypatch.setattr(main.sql_repository, "parameter_is_applicable", lambda _parameter: True)
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("image.png", make_image_bytes(), "image/png")},
        )
        assert response.status_code == 200
        prediction = response.json()
        assert prediction["predicted_parameter"] == "WC Cleanliness"
        assert prediction["predicted_rating"] == "Clean"
        assert prediction["auditor_confirmed_parameter"] is None

        confirmation = client.put(
            f"/predictions/{prediction['prediction_id']}/auditor-confirmation",
            json={
                "auditor_confirmed_parameter": "WC Cleanliness",
                "auditor_confirmed_rating": "Dirty",
                "auditor_confirmed_by": "auditor@example.test",
            },
        )
    assert confirmation.status_code == 200
    assert confirmation.json()["auditor_confirmed_rating"] == "Dirty"
    assert confirmation.json()["persistent"] is False


def test_rejects_invalid_image():
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
    assert response.status_code == 415
