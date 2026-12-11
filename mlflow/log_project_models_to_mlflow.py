"""Import existing project model checkpoints into MLflow as individual runs.

Run an inventory without uploading files:
    python mlflow/log_project_models_to_mlflow.py --dry-run

Import checkpoints:
    python mlflow/log_project_models_to_mlflow.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import mlflow


DEFAULT_MODEL_ROOTS = (
    Path(r"D:\top_accuracy_training"),
    Path(r"D:\top_accuracy_training_30_april"),
    Path(r"D:\top_accuracy_training_detection"),
    Path(r"D:\top_accuracy_training_detection_10_June"),
    Path(r"D:\top_accuracy_training_detection_parameter"),
    Path(r"D:\top_accuracy_training_resnet"),
    Path(r"D:\top_accuracy_training_segmentation"),
)
MODEL_SUFFIXES = {
    ".pt",
    ".pth",
    ".onnx",
    ".torchscript",
}
EXPERIMENT_NAME = "Project Model Checkpoints"
MODEL_CODE_PATH = Path(__file__).with_name("pyfunc_checkpoint_model.py")


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    root: Path
    relative_path: str
    task: str
    family: str
    checkpoint_role: str


def describe_checkpoint(path: Path, root: Path) -> Checkpoint:
    relative_path = path.relative_to(root).as_posix()
    components = {part.casefold() for part in path.parts}
    searchable_path = "/".join(path.parts).casefold()

    if "resnet" in searchable_path or path.suffix.casefold() in {".pth", ".h5", ".keras"}:
        task = "classification"
        family = "resnet" if "resnet" in searchable_path else "pytorch"
    elif any(token in components for token in {"segment", "segmentation"}):
        task, family = "segmentation", "ultralytics_yolo"
    elif any(token in components for token in {"detect", "detection"}):
        task, family = "detection", "ultralytics_yolo"
    elif any(token in components for token in {"classify", "classification"}):
        task, family = "classification", "ultralytics_yolo"
    elif path.suffix.casefold() == ".onnx":
        task, family = "unspecified", "onnx"
    elif path.suffix.casefold() in {".pt", ".torchscript"}:
        task, family = "unspecified", "pytorch_or_ultralytics"
    else:
        task, family = "unspecified", path.suffix.lstrip(".").casefold() or "unknown"

    stem = path.stem.casefold()
    if re.search(r"(?:^|[-_])best$", stem):
        checkpoint_role = "best"
    elif re.search(r"(?:^|[-_])last$", stem):
        checkpoint_role = "last"
    else:
        checkpoint_role = "checkpoint"

    return Checkpoint(
        path=path,
        root=root,
        relative_path=relative_path,
        task=task,
        family=family,
        checkpoint_role=checkpoint_role,
    )


def discover_checkpoints(roots: tuple[Path, ...]) -> tuple[list[Checkpoint], list[Path]]:
    checkpoints = []
    missing_roots = []
    seen_paths = set()

    for root in roots:
        if not root.is_dir():
            missing_roots.append(root)
            continue

        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.casefold() not in MODEL_SUFFIXES:
                continue
            resolved_path = path.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            checkpoints.append(describe_checkpoint(path, root))

    return checkpoints, missing_roots


def safe_run_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")[:180] or "model"


def registered_model_name(checkpoint: Checkpoint) -> str:
    model_path = Path(checkpoint.relative_path).as_posix().replace("/", "__")
    identity = f"{checkpoint.root.resolve()}\\{checkpoint.relative_path}"
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    readable_name = safe_run_name(f"{checkpoint.root.name}__{model_path}")[:160]
    return f"{readable_name}_{suffix}"


def log_checkpoint(checkpoint: Checkpoint, tracking_uri: str, experiment_name: str) -> str:
    import mlflow
    from mlflow.models.signature import ModelSignature
    from mlflow.types import ColSpec, Schema

    path = checkpoint.path
    stat = path.stat()
    metadata = {
        **asdict(checkpoint),
        "path": str(path.resolve()),
        "root": str(checkpoint.root.resolve()),
        "family": checkpoint.family,
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
        "format": path.suffix.casefold().lstrip("."),
        "tracking_uri": tracking_uri,
    }

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    run_name = safe_run_name(
        f"{checkpoint.root.name}__{checkpoint.relative_path.replace('/', '__')}"
    )
    requirements = [
        f"mlflow=={mlflow.__version__}",
        f"ultralytics=={_installed_version('ultralytics')}",
        f"pandas=={_installed_version('pandas')}",
    ]
    if path.suffix.casefold() == ".onnx":
        requirements.append("onnxruntime")
    if checkpoint.family == "resnet":
        requirements.extend([
            f"torch=={_installed_version('torch')}",
            f"torchvision=={_installed_version('torchvision')}",
            f"Pillow=={_installed_version('Pillow')}",
        ])

    signature = ModelSignature(
        inputs=Schema([ColSpec("string", "image_path")]),
        outputs=Schema([
            ColSpec("string", "image_path"),
            ColSpec("string", "task"),
            ColSpec("string", "predictions_json"),
        ]),
    )

    with tempfile.TemporaryDirectory(prefix="mlflow_model_metadata_") as temp_dir:
        metadata_path = Path(temp_dir) / "model_metadata.json"
        metadata["registered_model_name"] = registered_model_name(checkpoint)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({
                "model_family": checkpoint.family,
                "model_task": checkpoint.task,
                "checkpoint_role": checkpoint.checkpoint_role,
                "source_root": checkpoint.root.name,
                "source_relative_path": checkpoint.relative_path,
                "checkpoint_format": path.suffix.casefold().lstrip("."),
            })
            mlflow.log_params({
                "checkpoint_name": path.name,
                "checkpoint_size_bytes": stat.st_size,
                "checkpoint_role": checkpoint.checkpoint_role,
                "model_family": checkpoint.family,
                "model_task": checkpoint.task,
                "source_root": checkpoint.root.name,
                "source_relative_path": checkpoint.relative_path,
            })

            model_info = mlflow.pyfunc.log_model(
                name="model",
                python_model=str(MODEL_CODE_PATH),
                artifacts={
                    "weights": str(path.resolve()),
                    "metadata": str(metadata_path),
                },
                registered_model_name=registered_model_name(checkpoint),
                await_registration_for=0,
                pip_requirements=requirements,
                signature=signature,
            )
            metadata["model_uri"] = model_info.model_uri
            metadata["run_id"] = run.info.run_id
            metadata_path.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
            return run.info.run_id


def _installed_version(package_name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package_name)
    except PackageNotFoundError as error:
        raise RuntimeError(
            f"Cannot package an MLflow model because {package_name} is not installed."
        ) from error


def verify_tracking_server(tracking_uri: str) -> None:
    from mlflow.tracking import MlflowClient

    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        client.search_experiments(max_results=1)
        client.search_registered_models(max_results=1)
    except Exception as error:
        raise SystemExit(
            "Cannot access MLflow tracking server or model registry at "
            f"{tracking_uri}: {error}"
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track existing project checkpoints in MLflow."
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        type=Path,
        default=DEFAULT_MODEL_ROOTS,
        help="Model directories to scan recursively.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        help="MLflow tracking server URI.",
    )
    parser.add_argument(
        "--experiment",
        default=EXPERIMENT_NAME,
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching checkpoints and total size without connecting to MLflow.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = tuple(Path(root) for root in args.roots)
    checkpoints, missing_roots = discover_checkpoints(roots)

    for root in missing_roots:
        print(f"[missing root] {root}")
    if not checkpoints:
        raise SystemExit("No model checkpoints were found in the supplied roots.")

    total_bytes = sum(item.path.stat().st_size for item in checkpoints)
    print(f"Found {len(checkpoints)} model checkpoint(s).")
    print(f"Total upload size: {total_bytes / (1024 ** 3):.2f} GiB")
    for checkpoint in checkpoints:
        print(
            f"[{checkpoint.task}/{checkpoint.family}/{checkpoint.checkpoint_role}] "
            f"{checkpoint.path}"
        )

    if args.dry_run:
        print("Dry run complete; nothing was uploaded.")
        return

    print(f"MLflow tracking URI: {args.tracking_uri}")
    print(f"MLflow experiment: {args.experiment}")
    verify_tracking_server(args.tracking_uri)
    failed = []
    completed = 0
    for index, checkpoint in enumerate(checkpoints, start=1):
        try:
            run_id = log_checkpoint(checkpoint, args.tracking_uri, args.experiment)
            completed += 1
            print(f"[{index}/{len(checkpoints)}] Logged {checkpoint.path.name}: {run_id}")
        except Exception as error:
            failed.append((checkpoint.path, error))
            print(f"[{index}/{len(checkpoints)}] FAILED {checkpoint.path}: {error}")

    print(f"Completed: {completed}; failed: {len(failed)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
