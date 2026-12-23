from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare YOLO classification runs by best top-1 accuracy."
    )
    parser.add_argument(
        "--runs-dir",
        default="runs/classify/",
        help="Directory containing YOLO run folders.",
    )
    parser.add_argument(
        "--output",
        default="model_comparison.csv",
        help="Output CSV file for the summary table.",
    )
    return parser.parse_args()


def read_best_accuracy(results_file: Path) -> float | None:
    with results_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "metrics/accuracy_top1" not in (reader.fieldnames or []):
            return None

        best_accuracy: float | None = None
        for row in reader:
            raw_value = row.get("metrics/accuracy_top1", "").strip()
            if not raw_value:
                continue
            try:
                accuracy = float(raw_value)
            except ValueError:
                continue
            if best_accuracy is None or accuracy > best_accuracy:
                best_accuracy = accuracy

    return best_accuracy


def collect_rows(runs_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        results_file = run_dir / "results.csv"
        if not results_file.is_file():
            continue

        best_accuracy = read_best_accuracy(results_file)
        rows.append(
            {
                "model_name": run_dir.name,
                "best_accuracy_top1": "" if best_accuracy is None else f"{best_accuracy:.6f}",
            }
        )

    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    if not rows:
        print("No results.csv files found.")
        return

    model_width = max(len("model_name"), *(len(row["model_name"]) for row in rows))
    acc_width = max(len("best_accuracy_top1"), *(len(row["best_accuracy_top1"]) for row in rows))

    print(f"{'model_name':<{model_width}}  {'best_accuracy_top1':>{acc_width}}")
    print(f"{'-' * model_width}  {'-' * acc_width}")
    for row in rows:
        print(f"{row['model_name']:<{model_width}}  {row['best_accuracy_top1']:>{acc_width}}")


def save_rows(rows: list[dict[str, str]], output_file: Path) -> None:
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model_name", "best_accuracy_top1"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir).resolve()
    output_file = Path(args.output).resolve()

    if not runs_dir.is_dir():
        raise SystemExit(f"Runs directory not found: {runs_dir}")

    rows = collect_rows(runs_dir)
    print_summary(rows)
    save_rows(rows, output_file)
    print(f"\nSaved comparison CSV to: {output_file}")


if __name__ == "__main__":
    main()
