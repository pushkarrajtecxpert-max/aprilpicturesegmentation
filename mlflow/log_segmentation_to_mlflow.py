
from pathlib import Path
import mlflow

WEIGHTS_DIR = Path(r"D:\Sachin\all_parameter_new\weights")
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Toilet-Audit-Segmentation"

if not WEIGHTS_DIR.is_dir():
    raise FileNotFoundError(f"Weights directory not found: {WEIGHTS_DIR}")

pt_files = list(WEIGHTS_DIR.glob("*.pt"))

if not pt_files:
    raise FileNotFoundError(f"No .pt model files found in {WEIGHTS_DIR}")

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="all_parameter_new_segmentation") as run:
    mlflow.set_tags({
        "model_type": "YOLO segmentation",
        "model_family": "Ultralytics YOLO",
        "source_directory": str(WEIGHTS_DIR),
        "registration_status": "artifact_logged"
    })

    mlflow.log_param("source_directory", str(WEIGHTS_DIR))
    mlflow.log_param("weights_file_count", len(pt_files))

    for model_file in pt_files:
        mlflow.log_artifact(
            str(model_file),
            artifact_path="weights"
        )
        print(f"Logged: {model_file.name}")

    print("\nMLflow logging completed.")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Run ID: {run.info.run_id}")
    print(f"Tracking URI: {TRACKING_URI}")
