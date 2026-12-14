"""
atr_move_images_by_jsc_domain_parameter.py
==========================================
Predict parameter ranking / rating on ATR & Audit images using YOLO classification
models listed in pt_files_list.csv.

Matches images from a manifest (.csv / .xlsx) using image columns (atr_photo1..3,
audit_photo1..3, BlobURL, ImageUrl), identifies each image's ParameterName, and
routes it directly to the corresponding parameter ranking model.

Filters to only parameter ranking / rating models (excluding category/parameter
classifiers, domain routers, and split models).

Usage:
    # Run prediction with defaults:
    python atr_move_images_by_jsc_domain_parameter.py

    # Custom manifest, images, and output:
    python atr_move_images_by_jsc_domain_parameter.py \
        --manifest "D:\\SeptemberPictures\\ATR_csv.csv" \
        --source_dir "D:\\SeptemberPictures\\Audit_Images" \
        --output_csv "D:\\aprilpicturesegmentation\\JSCPictures\\JSCPictures\\sorted_by_jsc\\yolo_predictions\\all_audit_yolo_predictions.csv"
"""

import os
import re
import csv
import time
import argparse
import pandas as pd
from urllib.parse import urlparse, unquote

try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# ============================================================
# CONFIGURATION & CONSTANTS
# ============================================================

DEFAULT_MANIFEST = r"D:\SeptemberPictures\ATR_csv.csv"
DEFAULT_SOURCE_DIR = r"D:\SeptemberPictures\ATR_Images"
DEFAULT_PT_LIST_CSV = r"D:\aprilpicturesegmentation\JSCPictures\pt_files_list.csv"
DEFAULT_OUTPUT_CSV = r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures\sorted_by_jsc\yolo_predictions\all_parameter_ranking_predictions.csv"
WEIGHTS_FILE = "best.pt"

REQUIRED_COLS = ["JSCName", "DomainName", "ParameterName"]
IMAGE_COLS = ["audit_photo1", "audit_photo2", "audit_photo3",
              "atr_photo1", "atr_photo2", "atr_photo3", "BlobURL", "ImageUrl"]
PERIOD_COLS = ["AuditMonth", "AuditCycle"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Exclude non-ranking models (category/domain level routers, split models, unrated models)
EXCLUDE_RUNS = [
    "all_categories",
    "all_parameter",
    "_split_model",
    "Attendance_model",          # classes=['nan']
    "Drainage_model",            # domain router: predicts chamber, pipe, slope, etc.
    "Electrical_model",          # domain router: predicts panel, fan, fixture, etc.
    "Equipment_model",           # domain router: predicts gloves, ladders, etc.
    "Infrastructure_model",      # domain router: predicts gate, floor, wall, etc.
    "Plumbing_model",            # domain router: predicts tap, basin, spray, etc.
    "Structural_model",          # domain router: predicts door, wall, plaster, etc.
    "Cleaning Materials_model"   # material classifier: broom, bucket, etc.
]

# Manual alias mappings for parameter names to model keys
PARAM_ALIASES = {
    "doordoorlock": "doorlock",
    "floormarbletiles": "floormarbletiles",
    "wallfinishplasterother": "wallfinishplasterother",
    "pumpmoter": "pumpandmoter",
    "switchesandboard": "switchesandboard",
}


def key_of(name):
    """Normalize string: 'Floor Marble/Tiles' -> 'floormarbletiles'."""
    k = re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))
    return PARAM_ALIASES.get(k, k)


def filename_from_value(value):
    """URL or plain path -> bare filename without query params or URL-encoding."""
    s = str(value).strip()
    path = urlparse(s).path if "://" in s else s
    return os.path.basename(unquote(path).replace("\\", "/"))


# ============================================================
# 1. LOAD MANIFEST
# ============================================================

def load_manifest(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = None
        for enc in ("utf-8-sig", "cp1252", "latin-1", "utf-16"):
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                print(f"Read manifest with encoding: {enc}")
                break
            except Exception:
                continue
        if df is None:
            raise ValueError(f"Could not decode manifest: {path}")

    # Normalize header whitespace and match column names case-insensitively
    df.columns = [str(c).strip() for c in df.columns]
    lookup = {c.lower(): c for c in df.columns}
    rename = {}
    for want in REQUIRED_COLS + IMAGE_COLS + PERIOD_COLS:
        if want.lower() in lookup:
            rename[lookup[want.lower()]] = want
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}\nColumns found: {list(df.columns)}")
    image_cols = [c for c in IMAGE_COLS if c in df.columns]
    if not image_cols:
        raise ValueError(f"No image columns found in manifest. Expected any of {IMAGE_COLS}")
    return df, image_cols


# ============================================================
# 2. INDEX SOURCE DIRECTORY
# ============================================================

def index_source_dir(source_dir):
    """Index every image file under source_dir by lowercase filename and stem."""
    by_name = {}
    by_stem = {}
    dupes = 0
    for root, _dirs, files in os.walk(source_dir):
        for f in files:
            if f.lower().endswith(IMAGE_EXTENSIONS):
                key = f.lower()
                full_path = os.path.join(root, f)
                if key in by_name:
                    dupes += 1
                by_name[key] = full_path
                stem = os.path.splitext(key)[0]
                by_stem[stem] = full_path
    if dupes:
        print(f"[warn] {dupes} duplicate filenames found in {source_dir}; last one indexed.")
    return by_name, by_stem


# ============================================================
# 3. LOAD PARAMETER RANKING MODELS
# ============================================================

def load_ranking_models(pt_list_csv, weights_file="best.pt", device=DEVICE):
    """Load only parameter ranking models from the CSV."""
    from ultralytics import YOLO

    pt_df = None
    for enc in ("utf-8-sig", "cp1252", "utf-16"):
        try:
            pt_df = pd.read_csv(pt_list_csv, encoding=enc)
            break
        except Exception:
            continue
    if pt_df is None or "FullName" not in pt_df.columns:
        raise SystemExit(f"Could not read 'FullName' column from {pt_list_csv}")

    model_specs = []
    for full in pt_df["FullName"].dropna().astype(str):
        if os.path.basename(full).lower() != weights_file.lower():
            continue
        run = os.path.basename(os.path.dirname(os.path.dirname(full)))
        low = run.lower()
        if any(x.lower() in low for x in EXCLUDE_RUNS):
            continue
        model_specs.append((run, full))

    print(f"\nParameter ranking models identified: {len(model_specs)}")
    loaded_models = {}
    for run, path in model_specs:
        if not os.path.exists(path):
            print(f"  [MISSING] Weights file skipped: {path}")
            continue
        try:
            model = YOLO(path)
            if getattr(model, "task", "classify") != "classify":
                print(f"  [SKIP] Not a classify task: {run}")
                continue
            base = re.sub(r"_model$", "", run)
            key = key_of(base)
            names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
            loaded_models[key] = {
                "run": run,
                "key": key,
                "model": model,
                "path": path,
                "classes": names
            }
            print(f"  [LOADED] {run} (Key: '{key}'): classes={names}")
        except Exception as e:
            print(f"  [ERROR] Loading {run} ({path}): {e}")

    print(f"Successfully loaded {len(loaded_models)} ranking models on device '{device}'.\n")
    return loaded_models


# ============================================================
# 4. MAIN PREDICTION PIPELINE
# ============================================================

def main():
    p = argparse.ArgumentParser(description="Predict parameter ranking for images using YOLO models.")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path to manifest (.csv or .xlsx)")
    p.add_argument("--source_dir", default=DEFAULT_SOURCE_DIR, help="Directory containing images")
    p.add_argument("--pt_list_csv", default=DEFAULT_PT_LIST_CSV, help="CSV listing YOLO .pt model weights")
    p.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV, help="Path to output master predictions CSV")
    p.add_argument("--weights_file", default=WEIGHTS_FILE, choices=["best.pt", "last.pt"], help="Weights file to use")
    p.add_argument("--batch_size", type=int, default=32, help="YOLO inference batch size")
    p.add_argument("--chunk_size", type=int, default=128, help="Images sent to model at a time")
    p.add_argument("--resume", action="store_true", default=True, help="Resume and append to existing output CSV")
    p.add_argument("--device", default=DEVICE, help="Inference device: 0, cpu, etc.")
    args = p.parse_args()

    print("=" * 60)
    print("YOLO PARAMETER RANKING PREDICTION PIPELINE")
    print("=" * 60)
    print("Manifest:     ", args.manifest)
    print("Source Dir:   ", args.source_dir)
    print("Model List:   ", args.pt_list_csv)
    print("Output CSV:   ", args.output_csv)
    print("Device:       ", args.device)
    print("=" * 60)

    # 1. Load Manifest & Index Source Images
    df, image_cols = load_manifest(args.manifest)
    print(f"Manifest loaded: {len(df)} rows across {df['ParameterName'].nunique()} parameters.")

    print(f"Indexing image files under {args.source_dir} ...")
    by_name, by_stem = index_source_dir(args.source_dir)
    print(f"Total image files indexed: {len(by_name)}")

    # 2. Map Images to Parameters
    # image_tasks: model_key -> list of task dicts
    tasks_by_model = {}
    missing_images = []
    unmapped_params = {}

    for _, row in df.iterrows():
        jsc = str(row.get("JSCName", "")).strip()
        domain = str(row.get("DomainName", "")).strip()
        param = str(row.get("ParameterName", "")).strip()
        month = str(row.get("AuditMonth", "")).strip()
        cycle = str(row.get("AuditCycle", "")).strip()
        k = key_of(param)

        for col in image_cols:
            val = row.get(col)
            if pd.isna(val) or not str(val).strip():
                continue
            fname = filename_from_value(val)
            if not fname:
                continue

            src_path = by_name.get(fname.lower()) or by_stem.get(os.path.splitext(fname.lower())[0])
            if not src_path:
                missing_images.append((col, val, fname, param))
                continue

            task = {
                "JSC": jsc,
                "Domain": domain,
                "Parameter": param,
                "AuditMonth": month,
                "AuditCycle": cycle,
                "ImageColumn": col,
                "FileName": fname,
                "ImagePath": src_path,
            }
            tasks_by_model.setdefault(k, []).append(task)

    total_matched_images = sum(len(ts) for ts in tasks_by_model.values())
    print(f"Total matched image instances ready for prediction: {total_matched_images}")
    if missing_images:
        print(f"Note: {len(missing_images)} image references in manifest were not found in source_dir.")

    # 3. Load Models
    models = load_ranking_models(args.pt_list_csv, args.weights_file, args.device)

    # 4. Prepare Output CSV & Resume Support
    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fieldnames = [
        "JSC", "Domain", "Parameter", "AuditMonth", "AuditCycle",
        "ImageColumn", "FileName", "ImagePath", "ModelRun",
        "PredictedRanking", "Confidence"
    ]

    done_keys = set()
    append_mode = False
    if args.resume and os.path.exists(args.output_csv) and os.path.getsize(args.output_csv) > 0:
        try:
            prev = pd.read_csv(args.output_csv, usecols=["FileName", "Parameter", "ModelRun"],
                               dtype=str, on_bad_lines="skip").dropna()
            done_keys = set(zip(prev["FileName"], prev["ModelRun"]))
            append_mode = True
            print(f"Resuming: {len(done_keys)} predictions already present in {args.output_csv}")
        except Exception as e:
            print(f"Could not read existing CSV for resume ({e}); writing fresh file.")
            done_keys = set()

    csv_file = open(args.output_csv, "a" if append_mode else "w", encoding="utf-8", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not append_mode:
        writer.writeheader()
        csv_file.flush()

    # 5. Run Prediction Model by Model
    total_saved = 0
    errors = 0
    start_time = time.time()

    for m_key, m_info in models.items():
        run_name = m_info["run"]
        model = m_info["model"]
        tasks = tasks_by_model.get(m_key, [])

        # Filter out already predicted
        todo = [t for t in tasks if (t["FileName"], run_name) not in done_keys]
        print(f"[{run_name}] {len(todo)} images to predict (total matched: {len(tasks)})")
        if not todo:
            continue

        model_start = time.time()
        n_model = 0

        for idx in range(0, len(todo), args.chunk_size):
            chunk = todo[idx:idx + args.chunk_size]
            by_img_path = {t["ImagePath"]: t for t in chunk}
            seen = set()

            try:
                img_sources = [t["ImagePath"] for t in chunk]
                results = model.predict(source=img_sources, stream=True, batch=args.batch_size,
                                        device=args.device, verbose=False)
                for res in results:
                    t_info = by_img_path.get(res.path)
                    if t_info is None:
                        continue
                    probs = res.probs
                    pred_class = res.names[int(probs.top1)]
                    conf = round(float(probs.top1conf) * 100, 2)

                    row_data = dict(t_info)
                    row_data["ModelRun"] = run_name
                    row_data["PredictedRanking"] = pred_class
                    row_data["Confidence"] = conf

                    writer.writerow(row_data)
                    csv_file.flush()
                    seen.add(res.path)
                    n_model += 1
                    total_saved += 1

            except Exception as batch_err:
                print(f"  Batch error on {run_name}: {batch_err}. Retrying chunk individually...")

            # Fallback for unhandled images in chunk
            for t in chunk:
                if t["ImagePath"] in seen:
                    continue
                try:
                    res = model.predict(source=t["ImagePath"], device=args.device, verbose=False)[0]
                    probs = res.probs
                    pred_class = res.names[int(probs.top1)]
                    conf = round(float(probs.top1conf) * 100, 2)

                    row_data = dict(t)
                    row_data["ModelRun"] = run_name
                    row_data["PredictedRanking"] = pred_class
                    row_data["Confidence"] = conf

                    writer.writerow(row_data)
                    csv_file.flush()
                    n_model += 1
                    total_saved += 1
                except Exception as img_err:
                    errors += 1
                    print(f"  Error on {t['FileName']}: {img_err}")

        rate = n_model / max(time.time() - model_start, 1e-6)
        print(f"  Finished {run_name}: {n_model} images predicted ({rate:.1f} img/s)")

    csv_file.close()

    # Parameters without a loaded model
    for k, tasks in tasks_by_model.items():
        if k not in models:
            param_name = tasks[0]["Parameter"] if tasks else k
            unmapped_params[param_name] = len(tasks)

    if unmapped_params and output_dir:
        no_model_csv = os.path.join(output_dir, "parameters_without_ranking_model.csv")
        pd.DataFrame(sorted(unmapped_params.items(), key=lambda x: -x[1]),
                     columns=["ParameterName", "ImageCount"]).to_csv(no_model_csv, index=False)
        print(f"\nSaved list of unmapped parameters: {no_model_csv}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("PREDICTION PIPELINE COMPLETE")
    print(f"Total predictions saved this run: {total_saved}")
    print(f"Total image errors:               {errors}")
    print(f"Elapsed time:                     {elapsed:.1f} s")
    print(f"Output Master CSV:                {args.output_csv}")
    print("=" * 60)


if __name__ == "__main__":
    main()
