from pathlib import Path

from toilet_audit_service.inference import YoloInferenceService
from toilet_audit_service.mapping import OBJECT_TO_PARAMETERS


def test_object_parameter_mapping_contains_existing_toilet_objects():
    assert "WC Cleanliness" in OBJECT_TO_PARAMETERS
    assert OBJECT_TO_PARAMETERS["WC Cleanliness"][0][0] == "WC Cleanliness"


def test_missing_model_is_reported_before_loading(tmp_path: Path):
    service = YoloInferenceService(tmp_path / "missing.pt", None)
    try:
        service.load()
    except FileNotFoundError as error:
        assert "missing.pt" in str(error)
    else:
        raise AssertionError("Missing model did not raise")
