import argparse
from pathlib import Path
import pandas as pd
from .config import load_config, ensure_output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Prediction CSV")
    parser.add_argument("--confidence-column", default="confidence")
    parser.add_argument("--group-column", default="predicted_class")
    args = parser.parse_args()

    cfg = load_config()
    out = ensure_output(cfg) / "evaluation"
    df = pd.read_csv(args.predictions)
    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "confidence_column_present": args.confidence_column in df.columns
    }
    if args.confidence_column in df.columns:
        conf = pd.to_numeric(df[args.confidence_column], errors="coerce").dropna()
        report.update({
            "mean_confidence": float(conf.mean()) if len(conf) else None,
            "low_confidence_count_below_0_50": int((conf < 0.50).sum()),
            "low_confidence_count_below_0_25": int((conf < 0.25).sum())
        })
    if args.group_column in df.columns:
        report["prediction_distribution"] = df[args.group_column].value_counts(dropna=False).to_dict()
    target = out / "monitoring_report.json"
    pd.Series(report).to_json(target, indent=2)
    print(pd.Series(report).to_string())
    print(f"Saved: {target}")
    print("Note: confidence is not accuracy. Accuracy/drift requires ground-truth labels.")

if __name__ == "__main__":
    main()
