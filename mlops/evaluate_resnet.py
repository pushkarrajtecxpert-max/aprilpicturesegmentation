import argparse
from pathlib import Path
import json
import mlflow
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from .predict_resnet import load_model
from .config import load_config, ensure_output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="ImageFolder validation directory: one subfolder per class")
    args = parser.parse_args()

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() and cfg["inference"]["device"] != "cpu" else "cpu"
    model, classes = load_model(args.model, cfg, device)
    size = int(cfg["resnet"]["image_size"])
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(args.data, transform=tfm)
    if dataset.classes != classes:
        raise ValueError(f"Dataset class order {dataset.classes} does not match configured order {classes}. Fix config.yaml.")
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = {
        "model": str(Path(args.model).resolve()),
        "dataset": str(Path(args.data).resolve()),
        "classes": classes,
        "accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=classes, zero_division=0, output_dict=True
        )
    }
    mlflow.set_tracking_uri(cfg["project"]["tracking_uri"])
    mlflow.set_experiment(cfg["project"]["experiment_name"])
    with mlflow.start_run(run_name=f"resnet_eval_{Path(args.model).stem}"):
        mlflow.log_param("model_family", "ResNet")
        mlflow.log_param("architecture", cfg["resnet"]["architecture"])
        mlflow.log_param("validation_dataset", args.data)
        for k in ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1"]:
            mlflow.log_metric(k, report[k])
        target = ensure_output(cfg) / "evaluation" / "resnet_evaluation.json"
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(target))
    print(json.dumps({k: report[k] for k in ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1"]}, indent=2))
    print(f"Detailed report: {target}")

if __name__ == "__main__":
    main()
