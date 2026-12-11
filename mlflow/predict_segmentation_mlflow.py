
from pathlib import Path
import sys
import json
import mlflow
from ultralytics import YOLO

WEIGHTS_DIR = Path(r"D:\Sachin\all_parameter_new\weights")
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Toilet-Audit-Segmentation"
OUTPUT_DIR = Path(r"D:\Sachin\mlflow_segmentation_predictions")

# Pass the sample image path as the first command-line argument.
if len(sys.argv) < 2:
    raise SystemExit(
        'Usage: python predict_segmentation_mlflow.py "D:\\path\\sample.jpg"'
    )

image_path = Path(sys.argv[1]).resolve()

if not image_path.is_file():
    raise FileNotFoundError(f"Sample image not found: {image_path}")

# Select best.pt when present; otherwise require exactly one .pt file.
best_path = WEIGHTS_DIR / "best.pt"
pt_files = list(WEIGHTS_DIR.glob("*.pt"))

if best_path.is_file():
    weights_path = best_path
elif len(pt_files) == 1:
    weights_path = pt_files[0]
else:
    raise RuntimeError(
        f"Could not select one weights file. Found: "
        f"{[p.name for p in pt_files]}. Specify the intended file in the script."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(weights_path))

# Prevent accidentally using a classification/detection model as segmentation.
if model.task != "segment":
    raise ValueError(
        f"This weights file reports task={model.task!r}, not 'segment'. "
        "Use the actual YOLO segmentation weights."
    )

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = model.predict(
    source=str(image_path),
    conf=0.25,
    save=False,
    verbose=False
)

result = results[0]
names = model.names
detections = []

if result.boxes is not None:
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        bbox = [round(float(v), 2) for v in box.xyxy[0].tolist()]

        detection = {
            "parameter_or_class": names[class_id],
            "class_id": class_id,
            "confidence": round(confidence, 4),
            "bbox_xyxy": bbox,
            "has_segmentation_mask": (
                result.masks is not None and i < len(result.masks.data)
            )
        }
        detections.append(detection)

# Save an annotated visualization.
annotated_path = OUTPUT_DIR / f"{image_path.stem}_segmentation.jpg"
annotated_image = result.plot()
import cv2
if not cv2.imwrite(str(annotated_path), annotated_image):
    raise RuntimeError(f"Could not save annotated image: {annotated_path}")

json_path = OUTPUT_DIR / f"{image_path.stem}_predictions.json"
json_path.write_text(
    json.dumps(detections, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

with mlflow.start_run(run_name=f"segment_{image_path.stem}") as run:
    mlflow.set_tags({
        "model_type": "YOLO segmentation",
        "model_task": model.task,
        "source_weights": str(weights_path),
        "sample_image": image_path.name
    })

    mlflow.log_param("weights_file", weights_path.name)
    mlflow.log_param("sample_image", image_path.name)
    mlflow.log_param("confidence_threshold", 0.25)
    mlflow.log_param("prediction_count", len(detections))

    mlflow.log_artifact(str(image_path), artifact_path="input")
    mlflow.log_artifact(str(annotated_path), artifact_path="output")
    mlflow.log_artifact(str(json_path), artifact_path="output")

    # Log individual detection values for convenient comparison in MLflow.
    for i, detection in enumerate(detections):
        mlflow.log_metric(
            f"detection_{i}_confidence",
            detection["confidence"]
        )
        mlflow.log_param(
            f"detection_{i}_class",
            detection["parameter_or_class"]
        )

    print("\nPredictions:")
    print(json.dumps(detections, indent=2, ensure_ascii=False))
    print(f"\nAnnotated image: {annotated_path}")
    print(f"Prediction JSON: {json_path}")
    print(f"MLflow run ID: {run.info.run_id}")
    print(f"View results: {TRACKING_URI}")
