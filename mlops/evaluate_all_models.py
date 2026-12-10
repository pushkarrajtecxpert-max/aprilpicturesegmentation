"""Automated smoke testing for YOLO (.pt) and ResNet-18 (.pth) checkpoints.

Run from the project root:
    python -m mlops.evaluate_all_models

The script reads config.yaml from the project root and writes CSV/JSON reports
under paths.output_root/model_testing. It logs one MLflow run per checkpoint.
"""
from __future__ import annotations

import csv
import json
import logging
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import yaml

LOG = logging.getLogger("model_testing")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CHECKPOINT_EXTENSIONS = {".pt", ".pth"}


def load_config() -> dict[str, Any]:
    config_path = Path("config.yaml")
    if not config_path.exists():
        raise FileNotFoundError("config.yaml was not found. Run this command from D:/aprilpicturesegmentation.")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_images(image_root: Path) -> list[Path]:
    if not image_root.exists():
        raise FileNotFoundError(f"Sample image folder does not exist: {image_root}")
    return sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def discover_checkpoints(config: dict[str, Any]) -> list[tuple[Path, str]]:
    paths = config.get("paths", {})
    roots: list[tuple[Path, str]] = []
    roots += [(Path(p), "YOLO") for p in paths.get("yolo_roots", [])]
    roots += [(Path(p), "RESNET") for p in paths.get("resnet_roots", [])]
    found: dict[str, tuple[Path, str]] = {}
    for root, family in roots:
        if not root.exists():
            LOG.warning("Model root not found: %s", root)
            continue
        for checkpoint in root.rglob("*"):
            if checkpoint.is_file() and checkpoint.suffix.lower() in CHECKPOINT_EXTENSIONS:
                key = str(checkpoint.resolve()).lower()
                # Prefer the explicitly configured family if roots overlap.
                found[key] = (checkpoint, family)
    return sorted(found.values(), key=lambda item: str(item[0]).lower())


def extract_confidences(result: Any) -> tuple[list[float], str, int]:
    """Return confidence values, prediction type and prediction count."""
    confidences: list[float] = []
    prediction_type = "no_prediction"
    count = 0

    probs = getattr(result, "probs", None)
    if probs is not None:
        prediction_type = "classification"
        top1 = getattr(probs, "top1conf", None)
        if top1 is not None:
            confidences.append(float(top1.item() if hasattr(top1, "item") else top1))
            count = 1
        return confidences, prediction_type, count

    boxes = getattr(result, "boxes", None)
    if boxes is not None:
        conf = getattr(boxes, "conf", None)
        if conf is not None:
            values = conf.tolist() if hasattr(conf, "tolist") else list(conf)
            confidences = [float(x) for x in values]
            count = len(confidences)
            prediction_type = "detection_or_segmentation"
    return confidences, prediction_type, count


def run_yolo(checkpoint: Path, images: list[Path], inference_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    rows: list[dict[str, Any]] = []
    for image_path in images:
        started = time.perf_counter()
        try:
            results = model.predict(
                source=str(image_path),
                conf=float(inference_cfg.get("confidence", 0.25)),
                imgsz=int(inference_cfg.get("image_size", 640)),
                device=str(inference_cfg.get("device", "cpu")),
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            result = results[0] if results else None
            if result is None:
                confidences, prediction_type, count = [], "no_result", 0
                names = ""
            else:
                confidences, prediction_type, count = extract_confidences(result)
                names_map = getattr(result, "names", {}) or {}
                class_ids: list[int] = []
                if getattr(result, "boxes", None) is not None and result.boxes.cls is not None:
                    raw_ids = result.boxes.cls.tolist()
                    class_ids = [int(x) for x in raw_ids]
                elif getattr(result, "probs", None) is not None:
                    class_ids = [int(result.probs.top1)]
                names = "; ".join(str(names_map.get(i, i)) for i in class_ids)
            rows.append({
                "image": str(image_path), "status": "SUCCESS", "prediction_type": prediction_type,
                "prediction_count": count,
                "mean_confidence": round(sum(confidences) / len(confidences), 6) if confidences else None,
                "max_confidence": round(max(confidences), 6) if confidences else None,
                "predicted_classes": names, "inference_ms": round(elapsed_ms, 3), "error": "",
            })
        except Exception as exc:
            rows.append({"image": str(image_path), "status": "INFERENCE_FAILED", "prediction_type": "",
                         "prediction_count": 0, "mean_confidence": None, "max_confidence": None,
                         "predicted_classes": "", "inference_ms": round((time.perf_counter()-started)*1000, 3),
                         "error": str(exc)})
    return rows


def run_resnet18(checkpoint: Path, images: list[Path], inference_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Load a ResNet-18 state_dict checkpoint with Clean/Damaged/Dirty classes.

    This adapter intentionally rejects unknown checkpoint formats/architectures.
    """
    import torch
    from PIL import Image
    from torchvision import models, transforms

    device_name = str(inference_cfg.get("device", "cpu"))
    device = torch.device(device_name if device_name != "0" else "cuda:0")
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        state = payload.get("state_dict", payload.get("model_state_dict", payload.get("model", payload)))
    else:
        raise TypeError("Expected a state_dict checkpoint; full-model pickle is not supported by this adapter.")
    if not isinstance(state, dict) or not state:
        raise TypeError("Checkpoint does not contain a recognizable state_dict.")
    state = {k.removeprefix("module."): v for k, v in state.items() if hasattr(v, "shape")}
    if not any(k.startswith("fc.") for k in state):
        raise ValueError("Checkpoint does not look like a torchvision ResNet-18 (fc layer not found).")
    num_classes = int(state["fc.weight"].shape[0])
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    class_names = inference_cfg.get("resnet_class_names", ["Clean", "Damaged", "Dirty"])
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    rows: list[dict[str, Any]] = []
    for image_path in images:
        started = time.perf_counter()
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess(image).unsqueeze(0).to(device)
            with torch.inference_mode():
                probabilities = torch.softmax(model(tensor), dim=1)[0]
            confidence, index = torch.max(probabilities, dim=0)
            class_index = int(index.item())
            class_name = class_names[class_index] if class_index < len(class_names) else str(class_index)
            rows.append({"image": str(image_path), "status": "SUCCESS", "prediction_type": "classification",
                         "prediction_count": 1, "mean_confidence": round(float(confidence.item()), 6),
                         "max_confidence": round(float(confidence.item()), 6), "predicted_classes": class_name,
                         "inference_ms": round((time.perf_counter()-started)*1000, 3), "error": ""})
        except Exception as exc:
            rows.append({"image": str(image_path), "status": "INFERENCE_FAILED", "prediction_type": "classification",
                         "prediction_count": 0, "mean_confidence": None, "max_confidence": None,
                         "predicted_classes": "", "inference_ms": round((time.perf_counter()-started)*1000, 3),
                         "error": str(exc)})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["image", "status", "prediction_type", "prediction_count", "mean_confidence",
              "max_confidence", "predicted_classes", "inference_ms", "error"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(checkpoint: Path, family: str, rows: list[dict[str, Any]], load_ms: float,
              load_status: str, load_error: str = "") -> dict[str, Any]:
    successful = [r for r in rows if r["status"] == "SUCCESS"]
    failed = [r for r in rows if r["status"] != "SUCCESS"]
    timings = [r["inference_ms"] for r in successful]
    confidences = [r["mean_confidence"] for r in successful if r["mean_confidence"] is not None]
    predictions = sum(r["prediction_count"] for r in successful)
    return {
        "checkpoint": str(checkpoint), "family": family, "load_status": load_status,
        "load_time_ms": round(load_ms, 3), "images_tested": len(rows),
        "images_succeeded": len(successful), "images_failed": len(failed),
        "success_rate_pct": round(100 * len(successful) / len(rows), 2) if rows else 0,
        "total_predictions": predictions,
        "avg_inference_ms": round(sum(timings) / len(timings), 3) if timings else None,
        "avg_confidence": round(sum(confidences) / len(confidences), 6) if confidences else None,
        "load_error": load_error,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config()
    project_cfg = config.get("project", {})
    paths_cfg = config.get("paths", {})
    inference_cfg = config.get("inference", {})
    tracking_uri = project_cfg.get("tracking_uri", "http://127.0.0.1:5000")
    experiment_name = project_cfg.get("experiment_name", "Toilet_Audit_Model_Management")
    output_root = Path(paths_cfg.get("output_root", "D:/MLOps_Project/output")) / "model_testing"
    output_root.mkdir(parents=True, exist_ok=True)

    images = get_images(Path(paths_cfg.get("image_root", "D:/aprilpicturesegmentation/sample_test_pictures")))
    checkpoints = discover_checkpoints(config)
    LOG.info("Discovered %d checkpoints and %d sample images", len(checkpoints), len(images))
    if not checkpoints:
        raise RuntimeError("No .pt or .pth checkpoints were found in the configured model roots.")
    if not images:
        raise RuntimeError("No supported images were found in the configured sample image folder.")

    mlflow_ready = True
    mlflow.set_tracking_uri(tracking_uri)
    try:
        mlflow.set_experiment(experiment_name)
    except Exception as exc:
        mlflow_ready = False
        LOG.warning("MLflow is unavailable; tests will continue and reports will be saved locally: %s", exc)
    all_summaries: list[dict[str, Any]] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for number, (checkpoint, family) in enumerate(checkpoints, start=1):
        safe_name = "_".join(checkpoint.parts[-3:]).replace(":", "").replace("\\", "_").replace("/", "_")
        model_dir = output_root / f"{number:04d}_{safe_name}_{stamp}"
        model_dir.mkdir(parents=True, exist_ok=True)
        LOG.info("[%d/%d] Testing %s", number, len(checkpoints), checkpoint)
        rows: list[dict[str, Any]] = []
        load_started = time.perf_counter()
        load_status, load_error = "SUCCESS", ""
        try:
            if family == "YOLO":
                rows = run_yolo(checkpoint, images, inference_cfg)
            else:
                rows = run_resnet18(checkpoint, images, inference_cfg)
        except Exception as exc:
            load_status, load_error = "LOAD_FAILED_OR_UNSUPPORTED", f"{type(exc).__name__}: {exc}"
            LOG.exception("Could not test checkpoint %s", checkpoint)
        load_ms = (time.perf_counter() - load_started) * 1000
        summary = summarize(checkpoint, family, rows, load_ms, load_status, load_error)
        summary["test_run_timestamp"] = stamp
        summary["note"] = "Smoke test only; no ground-truth accuracy metrics are calculated."
        all_summaries.append(summary)

        csv_path = model_dir / "image_predictions.csv"
        json_path = model_dir / "summary.json"
        write_csv(csv_path, rows)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        try:
            if not mlflow_ready:
                raise RuntimeError("MLflow experiment could not be initialized; see warning above.")
            with mlflow.start_run(run_name=f"smoke_{checkpoint.stem}_{number}"):
                mlflow.set_tags({"checkpoint_path": str(checkpoint), "model_family": family,
                                 "test_type": "inference_smoke_test", "load_status": load_status})
                mlflow.log_param("checkpoint", str(checkpoint))
                mlflow.log_param("sample_image_count", len(images))
                mlflow.log_param("confidence_threshold", float(inference_cfg.get("confidence", 0.25)))
                mlflow.log_metric("images_tested", len(rows))
                mlflow.log_metric("images_succeeded", summary["images_succeeded"])
                mlflow.log_metric("images_failed", summary["images_failed"])
                mlflow.log_metric("success_rate_pct", summary["success_rate_pct"])
                mlflow.log_metric("load_time_ms", load_ms)
                if summary["avg_inference_ms"] is not None:
                    mlflow.log_metric("avg_inference_ms", summary["avg_inference_ms"])
                if summary["avg_confidence"] is not None:
                    mlflow.log_metric("avg_confidence", summary["avg_confidence"])
                mlflow.log_artifact(str(csv_path), artifact_path="testing_report")
                mlflow.log_artifact(str(json_path), artifact_path="testing_report")
        except Exception as exc:
            summary["mlflow_logging_error"] = f"{type(exc).__name__}: {exc}"
            LOG.exception("MLflow logging failed for %s", checkpoint)

        LOG.info("Result: %s | %d/%d images succeeded", load_status,
                 summary["images_succeeded"], summary["images_tested"])

    summary_csv = output_root / f"all_models_summary_{stamp}.csv"
    summary_json = output_root / f"all_models_summary_{stamp}.json"
    if all_summaries:
        with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(all_summaries)
    summary_json.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    try:
        if not mlflow_ready:
            raise RuntimeError("MLflow experiment could not be initialized; overall reports are saved locally.")
        with mlflow.start_run(run_name=f"all_models_smoke_test_{stamp}"):
            mlflow.log_artifact(str(summary_csv), artifact_path="overall_summary")
            mlflow.log_artifact(str(summary_json), artifact_path="overall_summary")
            mlflow.log_metric("checkpoints_discovered", len(checkpoints))
            mlflow.log_metric("checkpoints_loadable", sum(1 for x in all_summaries if x["load_status"] == "SUCCESS"))
    except Exception:
        LOG.exception("Could not log overall summary to MLflow")

    print("\n========== AUTOMATED MODEL TESTING COMPLETE ==========")
    print(f"Checkpoints discovered : {len(checkpoints)}")
    print(f"Images per checkpoint  : {len(images)}")
    print(f"Summary CSV             : {summary_csv}")
    print(f"Summary JSON            : {summary_json}")
    print("======================================================")


if __name__ == "__main__":
    main()
