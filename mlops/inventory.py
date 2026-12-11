from pathlib import Path
import pandas as pd
from .config import load_config, ensure_output

WEIGHT_SUFFIXES = {".pt", ".pth"}

def scan_roots(roots, model_family):
    rows = []
    for root_value in roots:
        root = Path(root_value)
        if not root.exists():
            rows.append({
                "model_family": model_family, "model_path": str(root),
                "model_name": root.name, "exists": False, "size_mb": None,
                "modified": None, "status": "ROOT_NOT_FOUND"
            })
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES:
                stat = path.stat()
                rows.append({
                    "model_family": model_family,
                    "model_path": str(path.resolve()),
                    "model_name": path.name,
                    "exists": True,
                    "size_mb": round(stat.st_size / (1024 * 1024), 3),
                    "modified": pd.Timestamp(stat.st_mtime, unit="s"),
                    "status": "DISCOVERED"
                })
    return rows

def main():
    cfg = load_config()
    output = ensure_output(cfg)
    rows = []
    rows += scan_roots(cfg["paths"].get("yolo_roots", []), "YOLO")
    rows += scan_roots(cfg["paths"].get("resnet_roots", []), "RESNET")
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["model_path"])
    target = output / "inventory" / "model_inventory.csv"
    df.to_csv(target, index=False)
    print(f"Discovered {len(df)} inventory entries")
    print(f"Saved: {target}")

if __name__ == "__main__":
    main()
