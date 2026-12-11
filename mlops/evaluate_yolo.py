import argparse
import json
from pathlib import Path
import mlflow
from ultralytics import YOLO
from .config import load_config, ensure_output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .pt model")
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML or classification dataset folder")
    parser.add_argument("--task", choices=["classify", "detect", "segment"], required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    cfg = load_config()
    output = ensure_output(cfg) / "evaluation"
    model = YOLO(args.model, task=args.task)

    mlflow.set_tracking_uri(cfg["project"]["tracking_uri"])
    mlflow.set_experiment(cfg["project"]["experiment_name"])

    with mlflow.start_run(run_name=args.name or f"eval_{Path(args.model).stem}"):
        mlflow.log_param("model_path", str(Path(args.model).resolve()))
        mlflow.log_param("task", args.task)
        mlflow.log_param("evaluation_data", args.data)
        metrics = model.val(data=args.data, imgsz=cfg["inference"]["image_size"],
                            device=cfg["inference"]["device"])
        results = {}
        results_dict = getattr(metrics, "results_dict", {}) or {}
        for key, value in results_dict.items():
            try:
                number = float(value)
                if number == number:
                    mlflow.log_metric(key.replace("/", "_"), number)
                    results[key] = number
            except (TypeError, ValueError):
                pass
        report = output / f"{Path(args.model).stem}_evaluation.json"
        report.write_text(json.dumps({
            "model": str(Path(args.model).resolve()),
            "task": args.task,
            "metrics": results
        }, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(report))
        print(json.dumps(results, indent=2))
        print(f"Report saved: {report}")

if __name__ == "__main__":
    main()
