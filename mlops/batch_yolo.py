import argparse
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
from .config import load_config, ensure_output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, help="Image file or folder")
    parser.add_argument("--task", choices=["classify", "detect", "segment"], required=True)
    args = parser.parse_args()

    cfg = load_config()
    output = ensure_output(cfg) / "predictions"
    model = YOLO(args.model, task=args.task)
    rows = []

    for result in model.predict(
        source=args.source,
        conf=cfg["inference"]["confidence"],
        imgsz=cfg["inference"]["image_size"],
        device=cfg["inference"]["device"],
        save=True,
        project=str(output),
        name=Path(args.model).stem
    ):
        row = {"image": str(result.path), "task": args.task}
        if args.task == "classify" and result.probs is not None:
            top = int(result.probs.top1)
            row["predicted_class"] = result.names[top]
            row["confidence"] = float(result.probs.top1conf)
        elif result.boxes is not None and len(result.boxes):
            for i, box in enumerate(result.boxes):
                row[f"box_{i}_class"] = result.names[int(box.cls.item())]
                row[f"box_{i}_confidence"] = float(box.conf.item())
        rows.append(row)

    csv_path = output / f"{Path(args.model).stem}_predictions.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Saved predictions: {csv_path}")

if __name__ == "__main__":
    main()
