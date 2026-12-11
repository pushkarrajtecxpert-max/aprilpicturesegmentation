from pathlib import Path
import sys
from types import SimpleNamespace


PORTAL = Path(__file__).parents[1] / "portal.py"
sys.path.insert(0, str(PORTAL.parent))
import portal


def test_serialize_run_includes_metrics_params_and_tags():
    run = SimpleNamespace(
        info=SimpleNamespace(
            run_id="run-123",
            experiment_id="7",
            status="FINISHED",
            start_time=1_700_000_000_000,
            end_time=1_700_000_002_000,
        ),
        data=SimpleNamespace(
            metrics={"accuracy": 0.94},
            params={"epochs": "10"},
            tags={"mlflow.runName": "baseline", "team": "vision"},
        ),
    )

    result = portal.serialize_run(run)

    assert result["run_id"] == "run-123"
    assert result["run_name"] == "baseline"
    assert result["metrics"] == {"accuracy": 0.94}
    assert result["params"] == {"epochs": "10"}
    assert result["tags"]["team"] == "vision"
    assert result["start_time"] == "2023-11-14T22:13:20+00:00"


def test_serialize_registered_model_includes_latest_versions():
    version = SimpleNamespace(
        version="3",
        status="READY",
        current_stage="Production",
        run_id="run-123",
        source="runs:/run-123/model",
        creation_timestamp=1_700_000_000_000,
        last_updated_timestamp=1_700_000_001_000,
        description="validated model",
    )
    model = SimpleNamespace(
        name="vision-model",
        description="Image classifier",
        creation_timestamp=1_700_000_000_000,
        last_updated_timestamp=1_700_000_001_000,
        latest_versions=[version],
    )

    result = portal.serialize_registered_model(model)

    assert result["name"] == "vision-model"
    assert result["versions"][0]["version"] == "3"
    assert result["versions"][0]["stage"] == "Production"
    assert result["versions"][0]["run_id"] == "run-123"


def test_display_tracking_uri_hides_credentials_and_query_parameters():
    uri = "https://user:secret@example.com/mlflow?token=private"

    assert portal.display_tracking_uri(uri) == "https://example.com/mlflow"
