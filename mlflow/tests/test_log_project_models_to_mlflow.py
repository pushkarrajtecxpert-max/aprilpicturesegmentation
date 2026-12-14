import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "log_project_models_to_mlflow.py"
sys.path.insert(0, str(SCRIPT.parent))
import log_project_models_to_mlflow as importer


def test_discover_checkpoints_classifies_task_and_skips_duplicate_paths(tmp_path):
    root = tmp_path / "training"
    best = root / "runs" / "segment" / "bin" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")
    (best.parent / "notes.txt").write_text("not a checkpoint", encoding="utf-8")

    checkpoints, missing = importer.discover_checkpoints((root, root))

    assert missing == []
    assert len(checkpoints) == 1
    assert checkpoints[0].task == "segmentation"
    assert checkpoints[0].family == "ultralytics_yolo"
    assert checkpoints[0].checkpoint_role == "best"
    assert checkpoints[0].relative_path.endswith("best.pt")


def test_discover_checkpoints_reports_missing_roots(tmp_path):
    missing_root = tmp_path / "missing"

    checkpoints, missing = importer.discover_checkpoints((missing_root,))

    assert checkpoints == []
    assert missing == [missing_root]


def test_describe_checkpoint_recognizes_resnet_model(tmp_path):
    root = tmp_path / "top_accuracy_training_resnet"
    checkpoint = root / "Bin" / "resnet50_best.pth"

    details = importer.describe_checkpoint(checkpoint, root)

    assert details.task == "classification"
    assert details.family == "resnet"
    assert details.checkpoint_role == "best"
