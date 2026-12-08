import asyncio
import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType

import httpx
import pytest


@pytest.fixture
def recommendation_module(monkeypatch: pytest.MonkeyPatch):
    ultralytics_stub = ModuleType("ultralytics")
    ultralytics_stub.YOLO = lambda _weights: object()

    pyodbc_stub = ModuleType("pyodbc")
    pyodbc_stub.drivers = lambda: []
    pyodbc_stub.connect = lambda *_args, **_kwargs: pytest.fail(
        "CI tests must not connect to SQL Server"
    )

    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics_stub)
    monkeypatch.setitem(sys.modules, "pyodbc", pyodbc_stub)

    source = Path(__file__).parents[1] / "top3recommendation.py"
    spec = importlib.util.spec_from_file_location(
        "top3recommendation_ci_test_target",
        source,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def application(recommendation_module):
    return recommendation_module.app


def test_health_endpoint_starts_without_model_weights_or_database(
    application,
) -> None:
    async def get_health():
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/")

    response = asyncio.run(get_health())
    assert response.status_code == 200
    assert response.json()["message"] == "YOLO Prediction API is running"


def test_recommendations_use_selected_filters_without_prediction(
    recommendation_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_filters = {}

    def fake_fetch(**filters):
        requested_filters.update(filters)
        return [{"BlobURL": "https://example.test/atr.jpg"}]

    def prediction_must_not_run(*_args, **_kwargs):
        pytest.fail("ATR lookup must not invoke parameter prediction")

    monkeypatch.setattr(
        recommendation_module,
        "fetch_top_atr_recommendations",
        fake_fetch,
    )
    monkeypatch.setattr(
        recommendation_module,
        "handle_predict",
        prediction_must_not_run,
    )
    monkeypatch.setattr(
        recommendation_module,
        "get_parameter_prediction_applicability",
        prediction_must_not_run,
    )

    async def post_recommendations():
        transport = httpx.ASGITransport(app=recommendation_module.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/recommendations/top-3",
                data={
                    "jsc": "JSC One",
                    "parameter": "Bin",
                    "zone": "Male",
                },
            )

    response = asyncio.run(post_recommendations())
    assert response.status_code == 200
    assert response.json()["recommendation_count"] == 1
    assert response.json()["positive_only"] is True
    assert requested_filters == {
        "parameter_name": "Bin",
        "jsc_name": "JSC One",
        "zone_name": "Male",
    }


def test_recommendations_include_only_positive_atr_predictions(
    recommendation_module,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "ATR_csv.csv"
    manifest_path.write_text(
        ",ParameterName,DomainName,JSCName,Zone,AuditMonth,AuditCycle,"
        "atr_photo1,atr_photo2,atr_photo3\n"
        "1,Bin,Cleanliness & Hygiene,JSC One,Male,Apr-26,Cycle 1,"
        "https://images.test/positive.jpg,"
        "https://images.test/negative.jpg,"
        "\n"
        "2,Bin,Cleanliness & Hygiene,JSC One,Common,Apr-26,Cycle 1,"
        "https://images.test/other-zone.jpg,"
        "https://images.test/common.jpg,\n",
        encoding="utf-8",
    )
    predictions_path = tmp_path / "ranking.csv"
    predictions_path.write_text(
        "JSC,Parameter,FileName,PredictedRanking,Confidence\n"
        "JSC One,Bin,positive.jpg,Good,91\n"
        "JSC One,Bin,negative.jpg,Dirty,99\n"
        "JSC One,Bin,other-zone.jpg,Good,99\n"
        "JSC One,Bin,common.jpg,Good,99\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ATR_CSV_PATH", str(manifest_path))
    monkeypatch.setenv("ATR_RANKING_PREDICTIONS_CSV", str(predictions_path))
    monkeypatch.setattr(
        recommendation_module,
        "get_rating_type",
        lambda _parameter, rating: "Positive" if rating == "Good" else "Negative",
    )

    recommendations = recommendation_module.fetch_top_atr_recommendations(
        parameter_name="Bin",
        jsc_name="JSC One",
        zone_name="Male",
    )

    assert [item["BlobURL"] for item in recommendations] == [
        "https://images.test/positive.jpg"
    ]
    assert recommendations[0]["PredictedRatingType"] == "Positive"


def test_atr_filter_options_are_loaded_from_manifest(
    application,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "ATR_csv.csv"
    manifest_path.write_text(
        ",ParameterName,JSCName,Zone\n"
        "1,Bin,JSC One,Male\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ATR_CSV_PATH", str(manifest_path))

    async def get_filters():
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/recommendations/filters")

    response = asyncio.run(get_filters())
    assert response.status_code == 200
    options = response.json()
    assert options == {
        "parameters": ["Bin"],
        "jscs": ["JSC One"],
        "zones": ["Male"],
    }
