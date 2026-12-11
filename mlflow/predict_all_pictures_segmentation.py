
from pathlib import Path
import csv
import json
import re
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import mlflow
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------
SEG_WEIGHTS_DIR = Path(r"D:\Sachin\all_parameter_new\weights")
RESNET_ROOT = Path(r"D:\Sachin\Sep-2026_Resnet")
IMAGE_DIR = Path(r"D:\pictures_ai_sample2 - Copy\tests_pictures_sample")
OUTPUT_DIR = Path(r"D:\Sachin\segmentation_resnet_parameter_inference_results")

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Toilet-Audit-Segmentation"

YOLO_CONFIDENCE = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

# Aliases: map segmentation labels to your ResNet model folder names.
ALIASES = {
    "tapcondition": "tap",
    "tapconditionstatus": "tap",
    "soapdispenser": "soap",
    "soapdispensercondition": "soap",
    "handdryer": "handwash",
    "handwashstation": "handwash",
    "doorcondition": "doorcleaning",
    "door": "doorcleaning",
    "floor": "floorcleaning",
    "floorcondition": "floorcleaning",
    "bincondition": "bin",
    "lightfixturecondition": "lightfixture",
    "switchboard": "switchesandboard",
    "switchesboard": "switchesandboard",
    "pumpandmotor": "pumpmoter",
    "pumpmotor": "pumpmoter",
    "waterconnection": "watertankconnection",
    "waterconnectiontank": "watertankconnection",
    "wallfinish": "wallfinishplasterother",
    "walltilescondition": "walltiles",
    "washbasincondition": "washbasin",
    "entrancegatecondition": "entrancegate",
    "floormarbletiles": "floormarbletiles",
    "floortrapcondition": "floortrap",
    "flushtankcondition": "flushtank",
    "jet spray": "jetspray",
}

# ------------------------------------------------

def normalize_name(name):
    """Normalize labels for matching segmentation classes to ResNet folders."""
    value = str(name).lower().strip()
    value = re.sub(r"_model$", "", value)
    value = re.sub(r"[^a-z0-9]", "", value)
    return ALIASES.get(value, value)


def select_segmentation_weights():
    best = SEG_WEIGHTS_DIR / "best.pt"
    candidates = sorted(SEG_WEIGHTS_DIR.glob("*.pt"))

    if best.is_file():
        return best
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"No .pt weights found in {SEG_WEIGHTS_DIR}"
        )

    raise RuntimeError(
        "Multiple YOLO weights found. Set the correct segmentation weights "
        "explicitly. Files: " + ", ".join(p.name for p in candidates)
    )


def discover_resnet_models():
    """Find parameter-specific ResNet checkpoints."""
    models_by_parameter = {}

    for folder in RESNET_ROOT.iterdir():
        if not folder.is_dir():
            continue

        checkpoint = folder / "resnet50_best.pth"
        if checkpoint.is_file():
            parameter = normalize_name(folder.name)
            models_by_parameter[parameter] = checkpoint

    return models_by_parameter


def load_resnet(checkpoint_path):
    """
    Load a standard torchvision ResNet50 checkpoint.
    Assumes training used torchvision ResNet50 with a replaced final layer.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint: {checkpoint_path}")

    state_dict = checkpoint.get("model_state_dict")
    class_names = checkpoint.get("class_names")
    num_classes = checkpoint.get("num_classes")
    image_size = checkpoint.get("image_size", 224)

    if state_dict is None or class_names is None or num_classes is None:
        raise ValueError(
            f"Missing model_state_dict, class_names or num_classes in "
            f"{checkpoint_path}"
        )

    if isinstance(image_size, (tuple, list)):
        image_size = tuple(int(v) for v in image_size)
    else:
        image_size = (int(image_size), int(image_size))

    if len(class_names) != int(num_classes):
        raise ValueError(
            f"num_classes does not match class_names in {checkpoint_path}"
        )

    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, int(num_classes))
    net.load_state_dict(state_dict, strict=True)
    net.eval().to(DEVICE)

    # Standard ImageNet normalization. Confirm this matches training.
    preprocess = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return {
        "model": net,
        "class_names": list(class_names),
        "image_size": image_size,
        "preprocess": preprocess,
        "checkpoint": str(checkpoint_path)
    }


def predict_resnet(crop_rgb, loaded_model):
    """Return top predicted class and probability."""
    if crop_rgb is None or crop_rgb.size == 0:
        raise ValueError("Empty parameter crop")

    pil_image = Image.fromarray(crop_rgb)
    tensor = loaded_model["preprocess"](pil_image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = loaded_model["model"](tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, class_index = torch.max(probabilities, dim=0)

    index = int(class_index.item())

    return {
        "resnet_predicted_class": loaded_model["class_names"][index],
        "resnet_confidence": round(float(confidence.item()), 4),
        "resnet_class_index": index
    }


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Input directory not found: {IMAGE_DIR}")

    images = sorted(
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise RuntimeError(f"No pictures found in {IMAGE_DIR}")

    seg_weights = select_segmentation_weights()
    segmenter = YOLO(str(seg_weights))

    if segmenter.task != "segment":
        raise ValueError(
            f"{seg_weights.name} task is {segmenter.task!r}, not 'segment'"
        )

    checkpoint_paths = discover_resnet_models()
    if not checkpoint_paths:
        raise FileNotFoundError(
            f"No resnet50_best.pth files found below {RESNET_ROOT}"
        )

    # Cache each model so it is loaded only once.
    loaded_resnets = {}
    for parameter_key, checkpoint_path in checkpoint_paths.items():
        try:
            loaded_resnets[parameter_key] = load_resnet(checkpoint_path)
            print(f"Loaded ResNet: {checkpoint_path}")
        except Exception as exc:
            print(f"WARNING: Could not load {checkpoint_path}: {exc}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    annotated_dir = OUTPUT_DIR / "annotated"
    annotated_dir.mkdir(exist_ok=True)

    summary_csv = OUTPUT_DIR / "predictions_summary.csv"
    json_path = OUTPUT_DIR / "predictions.json"

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    all_rows = []
    errors = []
    start = time.time()

    with mlflow.start_run(
        run_name="YOLO_segmentation_plus_parameter_ResNet50_batch"
    ) as run:
        mlflow.set_tags({
            "pipeline": "YOLO-segmentation+parameter-ResNet50",
            "yolo_task": segmenter.task,
            "segmentation_weights": seg_weights.name,
            "resnet_root": str(RESNET_ROOT),
            "input_directory": str(IMAGE_DIR),
            "device": DEVICE
        })
        mlflow.log_param("yolo_confidence_threshold", YOLO_CONFIDENCE)
        mlflow.log_param("input_image_count", len(images))
        mlflow.log_param("resnet_model_count", len(loaded_resnets))

        for image_number, image_path in enumerate(images, start=1):
            try:
                original_bgr = cv2.imread(str(image_path))
                if original_bgr is None:
                    raise ValueError("OpenCV could not read this image")

                original_rgb = cv2.cvtColor(
                    original_bgr, cv2.COLOR_BGR2RGB
                )
                height, width = original_rgb.shape[:2]

                result = segmenter.predict(
                    source=str(image_path),
                    conf=YOLO_CONFIDENCE,
                    save=False,
                    verbose=False
                )[0]

                relative = image_path.relative_to(IMAGE_DIR)
                safe_stem = "__".join(relative.with_suffix("").parts)
                annotated_path = annotated_dir / f"{safe_stem}_result.jpg"

                annotated_bgr = result.plot()
                if not cv2.imwrite(str(annotated_path), annotated_bgr):
                    raise RuntimeError("Could not save annotated image")

                detection_count = (
                    len(result.boxes) if result.boxes is not None else 0
                )

                for i in range(detection_count):
                    box = result.boxes[i]
                    class_id = int(box.cls.item())
                    yolo_class = segmenter.names[class_id]
                    yolo_conf = float(box.conf.item())

                    x1, y1, x2, y2 = [
                        int(round(v))
                        for v in box.xyxy[0].tolist()
                    ]

                    # Clip box coordinates to the image boundaries.
                    x1 = max(0, min(x1, width - 1))
                    x2 = max(0, min(x2, width))
                    y1 = max(0, min(y1, height - 1))
                    y2 = max(0, min(y2, height))

                    row = {
                        "image_path": str(image_path),
                        "image_name": image_path.name,
                        "yolo_parameter": str(yolo_class),
                        "yolo_class_id": class_id,
                        "yolo_confidence": round(yolo_conf, 4),
                        "bbox_xyxy": json.dumps([x1, y1, x2, y2]),
                        "resnet_model": "",
                        "resnet_predicted_class": "",
                        "resnet_confidence": "",
                        "resnet_class_index": "",
                        "status": "",
                        "error": ""
                    }

                    if x2 <= x1 or y2 <= y1:
                        row["status"] = "invalid_bbox"
                        row["error"] = "Bounding box has zero area"
                        all_rows.append(row)
                        continue

                    parameter_key = normalize_name(yolo_class)

                    # Match class name to the parameter-specific folder.
                    loaded = loaded_resnets.get(parameter_key)

                    if loaded is None:
                        row["status"] = "no_matching_resnet_model"
                        row["error"] = (
                            f"No ResNet folder matched '{yolo_class}' "
                            f"(normalized key: '{parameter_key}')"
                        )
                        all_rows.append(row)
                        continue

                    crop_rgb = original_rgb[y1:y2, x1:x2].copy()

                    # Optional: if desired, mask the crop to the detected
                    # segmentation region. This version uses the bbox crop.
                    try:
                        prediction = predict_resnet(crop_rgb, loaded)
                        row.update(prediction)
                        row["resnet_model"] = loaded["checkpoint"]
                        row["status"] = "success"
                    except Exception as exc:
                        row["status"] = "resnet_prediction_error"
                        row["error"] = str(exc)

                    all_rows.append(row)

                print(
                    f"[{image_number}/{len(images)}] {image_path.name}: "
                    f"{detection_count} segmentation detection(s)"
                )

            except Exception as exc:
                errors.append({
                    "image_path": str(image_path),
                    "error": str(exc)
                })
                all_rows.append({
                    "image_path": str(image_path),
                    "image_name": image_path.name,
                    "yolo_parameter": "",
                    "yolo_class_id": "",
                    "yolo_confidence": "",
                    "bbox_xyxy": "",
                    "resnet_model": "",
                    "resnet_predicted_class": "",
                    "resnet_confidence": "",
                    "resnet_class_index": "",
                    "status": "image_error",
                    "error": str(exc)
                })
                print(f"ERROR: {image_path.name}: {exc}")

        fields = [
            "image_path", "image_name", "yolo_parameter", "yolo_class_id",
            "yolo_confidence", "bbox_xyxy", "resnet_model",
            "resnet_predicted_class", "resnet_confidence",
            "resnet_class_index", "status", "error"
        ]

        with summary_csv.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)

        json_path.write_text(
            json.dumps(all_rows, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        elapsed = time.time() - start
        successful = sum(r["status"] == "success" for r in all_rows)
        unmatched = sum(
            r["status"] == "no_matching_resnet_model" for r in all_rows
        )

        mlflow.log_metric("images_discovered", len(images))
        mlflow.log_metric("detection_rows", len(all_rows))
        mlflow.log_metric("successful_resnet_predictions", successful)
        mlflow.log_metric("unmatched_resnet_models", unmatched)
        mlflow.log_metric("image_errors", len(errors))
        mlflow.log_metric("elapsed_seconds", elapsed)

        mlflow.log_artifact(str(summary_csv), artifact_path="results")
        mlflow.log_artifact(str(json_path), artifact_path="results")
        mlflow.log_artifacts(str(annotated_dir), artifact_path="annotated")

        print("\n========== PIPELINE COMPLETE ==========")
        print(f"Input images: {len(images)}")
        print(f"Detection/result rows: {len(all_rows)}")
        print(f"Successful ResNet predictions: {successful}")
        print(f"Unmatched ResNet models: {unmatched}")
        print(f"Image-level errors: {len(errors)}")
        print(f"Elapsed seconds: {elapsed:.1f}")
        print(f"CSV: {summary_csv}")
        print(f"JSON: {json_path}")
        print(f"Annotated images: {annotated_dir}")
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"MLflow UI: {TRACKING_URI}")


if __name__ == "__main__":
    main()
