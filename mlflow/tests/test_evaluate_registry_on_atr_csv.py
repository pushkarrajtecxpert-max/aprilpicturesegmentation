import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "evaluate_registry_on_atr_csv.py"
sys.path.insert(0, str(SCRIPT.parent))
import evaluate_registry_on_atr_csv as evaluator


def test_match_parameter_prefers_exact_match_when_normalized_labels_collide():
    parameter_names = {"Floor (Cleaning)", "Floor Cleaning"}

    assert evaluator.match_parameter("Floor (Cleaning)", parameter_names) == (
        "Floor (Cleaning)",
        None,
    )
    assert evaluator.match_parameter("Floor-Cleaning", parameter_names) == (
        None,
        "Parameter label is ambiguous in the CSV.",
    )


def test_checkpoint_parameter_extracts_model_folder_and_suffix():
    assert evaluator.checkpoint_parameter(
        "runs/classify/Door-Cleaning-_model/weights/best.pt"
    ) == "Door-Cleaning-"
    assert evaluator.checkpoint_parameter(
        "runs/segment/Bin/weights/best.pt"
    ) == "Bin"


def test_safe_blob_url_encodes_spaces_and_rejects_non_blob_hosts():
    assert evaluator.safe_blob_url(
        "https://example.blob.core.windows.net/container/a photo.jpg"
    ) == (
        "https://example.blob.core.windows.net/container/a%20photo.jpg"
    )

    try:
        evaluator.safe_blob_url("https://127.0.0.1/private")
    except ValueError as error:
        assert "Azure Blob Storage" in str(error)
    else:
        raise AssertionError("Non-blob URL was allowed.")
