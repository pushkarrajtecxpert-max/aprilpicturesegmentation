
from pathlib import Path
import re
import pandas as pd
import mlflow

from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from .config import load_config, ensure_output


def clean_name(value):
    """Convert a folder name into a safe registry name."""
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value))
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def get_parameter_name(model_path):
    """
    Example:
    WC Condition_model/weights/best.pt
    -> WC Condition

    For other structures, use the parent model folder.
    """
    parent = model_path.parent.parent.name

    if parent.lower().endswith("_model"):
        parent = parent[:-6]

    if not parent or parent.lower() == "weights":
        parent = model_path.stem

    return parent


def get_task(model_path):
    parts = [p.lower() for p in model_path.parts]

    if any("segment" in p for p in parts):
        return "SEGMENT"

    if any("detect" in p for p in parts):
        return "DETECT"

    if any("classify" in p for p in parts):
        return "CLASSIFY"

    return "UNKNOWN"


def ensure_registered_model(client, registered_name):
    try:
        client.get_registered_model(registered_name)
    except MlflowException:
        client.create_registered_model(registered_name)


def checkpoint_already_registered(client, registered_name, model_path):
    """Prevent duplicate registration of the same checkpoint path."""
    try:
        versions = client.search_model_versions(
            f"name='{registered_name}'"
        )

        for version in versions:
            if version.tags.get("model_path") == str(model_path):
                return True

    except Exception as exc:
        print(f"Could not check existing versions: {exc}")

    return False


def main():

    cfg = load_config()
    output = ensure_output(cfg)

    inventory_file = (
        output / "inventory" / "model_inventory.csv"
    )

    if not inventory_file.exists():
        raise SystemExit(
            "Run inventory first: python -m mlops.inventory"
        )

    df = pd.read_csv(inventory_file)

    df = df[
        (df["exists"].astype(str).str.lower() == "true")
        & df["model_family"].isin(["YOLO", "RESNET"])
    ]

    tracking_uri = cfg["project"]["tracking_uri"]
    experiment_name = cfg["project"]["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    client = MlflowClient(tracking_uri=tracking_uri)

    successful = 0
    skipped = 0
    failed = 0

    for _, row in df.iterrows():

        model_path = Path(row["model_path"])

        if not model_path.exists():
            print(f"File not found: {model_path}")
            skipped += 1
            continue

        family = str(row["model_family"]).upper()
        parameter = get_parameter_name(model_path)
        task = get_task(model_path)

        # One registry identity per parameter/task/family.
        registered_name = clean_name(
            f"ToiletAudit_{family}_{parameter}_{task}"
        )

        try:

            ensure_registered_model(client, registered_name)

            if checkpoint_already_registered(
                client, registered_name, model_path
            ):
                print(f"Already registered: {model_path}")
                skipped += 1
                continue

            with mlflow.start_run(
                run_name=f"{registered_name}_{model_path.stem}"
            ) as run:

                mlflow.log_param("model_family", family)
                mlflow.log_param("parameter_name", parameter)
                mlflow.log_param("model_task", task)
                mlflow.log_param("checkpoint_name", model_path.name)
                mlflow.log_param("model_path", str(model_path))

                mlflow.log_metric(
                    "file_size_mb",
                    round(model_path.stat().st_size / (1024 * 1024), 3)
                )

                mlflow.set_tag("evaluation_status", "NOT_EVALUATED")
                mlflow.set_tag("deployment_status", "NOT_APPROVED")
                mlflow.set_tag("model_path", str(model_path))

                # Log original checkpoint as a normal artifact.
                mlflow.log_artifact(
                    str(model_path),
                    artifact_path="checkpoint"
                )

                run_id = run.info.run_id

                # Register the artifact source directly.
                artifact_source = (
                    f"runs:/{run_id}/checkpoint/{model_path.name}"
                )

                version = client.create_model_version(
                    name=registered_name,
                    source=artifact_source,
                    run_id=run_id,
                    tags={
                        "model_path": str(model_path),
                        "model_family": family,
                        "parameter_name": parameter,
                        "task": task,
                        "checkpoint": model_path.name,
                        "evaluation_status": "NOT_EVALUATED",
                        "deployment_status": "NOT_APPROVED"
                    }
                )

                print(
                    f"SUCCESS: {registered_name} | "
                    f"Version: {version.version} | "
                    f"Checkpoint: {model_path.name}"
                )

                successful += 1

        except Exception as exc:
            print(f"FAILED: {model_path}")
            print(f"Reason: {exc}")
            failed += 1

    print("\n========== REGISTRATION SUMMARY ==========")
    print(f"Successfully registered: {successful}")
    print(f"Already registered/skipped: {skipped}")
    print(f"Failed: {failed}")
    print("===========================================")


if __name__ == "__main__":
    main()
