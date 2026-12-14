import os
import re
import csv
import time

import pandas as pd
from ultralytics import YOLO

try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"


# ============================================================
# CONFIGURATION
# ============================================================

# CSV that lists the model files (column "FullName", e.g. from  Get-ChildItem -Recurse *.pt)
PT_LIST_CSV = os.environ.get("PT_LIST_CSV", r"D:\aprilpicturesegmentation\JSCPictures\pt_files_list_run_model.csv")

# Which weights file of each run to use: "best.pt" or "last.pt"
WEIGHTS_FILE = "best.pt"

IMAGE_DIR = os.environ.get(
    "IMAGE_DIR", r"D:\SeptemberPictures\Audit_Images\sorted_by_jsc")

OUTPUT_ROOT = os.environ.get(
    "OUTPUT_ROOT",
    r"D:\SeptemberPictures\Audit_Images\sorted_by_jsc\yolo_predictions_run_model")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Runs to skip, matched against the run folder name (case-insensitive substring).
#   all_*  = the category / parameter-level classifiers, not per-parameter rating models
#   _split = duplicate "split" training runs of the same parameter
# Set to [] to use every model in the list.
EXCLUDE_RUNS = ["all_categories", "all_parameter", "_split_model"]

# Or, to use only some models, list parts of their names, e.g. ["Bin", "Door", "Tap"].
# [] = all models that are not excluded.
ONLY_RUNS = []

# Optional single-JSC filter used by atr_audit_compare_api.py.
# The match is case-insensitive and ignores punctuation/spacing.
JSC_FILTER = os.environ.get("JSC_FILTER", "").strip()

# True  = a picture is only run through the model whose name matches the picture's folder
#         parameter (sorted_by_jsc/<JSC>/<Domain>/<Parameter>/file). Much faster, and the
#         other models are not meant for that picture anyway.
# False = every picture goes through every model (42 models x every picture).
MATCH_FOLDER_PARAMETER = True

# True = continue an existing master CSV and skip predictions already in it.
RESUME = True

CHUNK = 128          # pictures sent to a model at a time
BATCH = 32           # YOLO inference batch size

MASTER_CSV = os.path.join(OUTPUT_ROOT, "audit_all_yolo_predictions.csv")
COLUMNS = ["JSC", "FileName", "RelativePath", "Parameter", "PredictedClass", "Confidence"]

os.makedirs(OUTPUT_ROOT, exist_ok=True)


def key_of(name):
    """'Floor Marble/Tiles', 'Floor Marble_Tiles' -> same key."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))


# ============================================================
# READ THE MODEL LIST
# ============================================================

print("============================================")
print("YOLO CLASSIFICATION PREDICTION")
print("============================================")
print("Device:", DEVICE)
print("Model list:", PT_LIST_CSV)
print("Image Directory:", IMAGE_DIR)
print("Output Directory:", OUTPUT_ROOT)

for enc in ("utf-8-sig", "cp1252", "utf-16"):
    try:
        pt_df = pd.read_csv(PT_LIST_CSV, encoding=enc)
        break
    except (UnicodeDecodeError, UnicodeError):
        pt_df = None
if pt_df is None or "FullName" not in pt_df.columns:
    raise SystemExit(f"Could not read a 'FullName' column from {PT_LIST_CSV}")

# This CSV has a "run model" column. Use only rows explicitly marked yes so
# unselected weights in the file are not loaded accidentally.
run_column = next((c for c in pt_df.columns if str(c).strip().lower() == "run model"), None)
if run_column is None:
    raise SystemExit(f"Missing 'run model' column in {PT_LIST_CSV}")
run_values = pt_df[run_column].fillna("").astype(str).str.strip().str.lower()
pt_df = pt_df[run_values.isin({"yes", "y", "true", "1", "run"})]
print(f"Rows marked to run: {len(pt_df)}")

model_specs = []          # (run_name, path)
for full in pt_df["FullName"].dropna().astype(str):
    if os.path.basename(full).lower() != WEIGHTS_FILE.lower():
        continue
    run = os.path.basename(os.path.dirname(os.path.dirname(full)))     # <run>\weights\best.pt
    low = run.lower()
    if any(x.lower() in low for x in EXCLUDE_RUNS):
        continue
    if ONLY_RUNS and not any(x.lower() in low for x in ONLY_RUNS):
        continue
    model_specs.append((run, full))

print(f"\nModels selected from the list: {len(model_specs)}")


# ============================================================
# FIND ALL IMAGES (RECURSIVE)
# ============================================================

output_root_abs = os.path.abspath(OUTPUT_ROOT)
images = []                # (path, jsc, filename, relative_path, folder_parameter)

for root, dirs, files in os.walk(IMAGE_DIR):
    dirs[:] = [d for d in dirs if os.path.abspath(os.path.join(root, d)) != output_root_abs]
    for filename in files:
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            path = os.path.join(root, filename)
            rel = os.path.relpath(path, IMAGE_DIR)
            parts = rel.split(os.sep)
            jsc = parts[0] if len(parts) > 1 else ""
            folder_param = parts[2] if len(parts) >= 4 else ""      # JSC / Domain / Parameter / file
            images.append((path, jsc, filename, rel, folder_param))

if JSC_FILTER:
    wanted_jsc = key_of(JSC_FILTER)
    images = [image for image in images if key_of(image[1]) == wanted_jsc]
    print(f"JSC filter: {JSC_FILTER}")

images.sort()
print("Images found:", len(images))
if not images:
    raise SystemExit("No images found. Check IMAGE_DIR.")

images_by_jsc = {}
for image in images:
    images_by_jsc.setdefault(image[1] or "(root-level images)", []).append(image)
print("JSC folders found:", len(images_by_jsc))


# ============================================================
# LOAD THE MODELS
# ============================================================

loaded = []                # dicts: run, key, model, path
for run, path in model_specs:
    if not os.path.exists(path):
        print("MISSING FILE, skipped:", path)
        continue
    try:
        model = YOLO(path)
        if getattr(model, "task", "classify") != "classify":
            print(f"NOT A CLASSIFICATION MODEL, skipped: {run} (task={model.task})")
            continue
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        base = re.sub(r"_model$", "", run)
        loaded.append({"run": run, "key": key_of(base), "model": model, "path": path})
        print(f"Loaded {run}: classes={names}")
    except Exception as e:
        print("ERROR loading model:", path)
        print(e)

print(f"\nSuccessfully loaded models: {len(loaded)}")
if not loaded:
    raise SystemExit("No models loaded. Check the model list.")


# ============================================================
# RESUME: WHICH (IMAGE, MODEL) PREDICTIONS ARE ALREADY SAVED?
# ============================================================

done = set()
append_mode = False

if RESUME and os.path.exists(MASTER_CSV) and os.path.getsize(MASTER_CSV) > 0:
    try:
        previous = pd.read_csv(MASTER_CSV, usecols=["RelativePath", "Parameter", "Confidence"],
                               dtype=str, on_bad_lines="skip").dropna()
        done = set(zip(previous["RelativePath"], previous["Parameter"]))
        append_mode = True
        with open(MASTER_CSV, "rb") as f:                       # finish a half-written last line
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) not in (b"\n", b"\r")
        if needs_newline:
            with open(MASTER_CSV, "a", encoding="utf-8", newline="") as f:
                f.write("\n")
        print(f"\nResuming: {len(done)} predictions already in {MASTER_CSV}")
    except Exception as resume_error:
        print("Could not read the existing master CSV, starting a fresh one:", resume_error)
        done, append_mode = set(), False


# ============================================================
# PREDICTION  (every prediction is written to the CSV immediately)
# ============================================================

csv_file = open(MASTER_CSV, "a" if append_mode else "w", encoding="utf-8", newline="")
writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
if not append_mode:
    writer.writeheader()
    csv_file.flush()

saved_this_run = 0
errors = 0
no_model_images = {}       # folder parameter -> count, for pictures with no matching model
model_keys = {m["key"] for m in loaded}
if MATCH_FOLDER_PARAMETER:
    for _p, _j, _f, _r, folder_param in images:
        if key_of(folder_param) not in model_keys:
            no_model_images[folder_param or "(no parameter folder)"] = \
                no_model_images.get(folder_param or "(no parameter folder)", 0) + 1


def save_prediction(model_run, info, result):
    """Write one prediction row and flush it to disk."""
    global saved_this_run
    probs = result.probs
    cls = result.names[int(probs.top1)]
    conf = float(probs.top1conf) * 100
    path, jsc, filename, rel, _fp = info
    writer.writerow({"JSC": jsc, "FileName": filename, "RelativePath": rel,
                     "Parameter": model_run, "PredictedClass": cls, "Confidence": round(conf, 2)})
    csv_file.flush()
    saved_this_run += 1
    return cls, conf


try:
    for jsc, jsc_images in sorted(images_by_jsc.items(), key=lambda item: item[0].lower()):
        print(f"\n========== JSC: {jsc} ({len(jsc_images)} images) ==========")
        jsc_saved = 0
        for m in loaded:
            run = m["run"]
            todo = [im for im in jsc_images
                    if (im[3], run) not in done
                    and (not MATCH_FOLDER_PARAMETER or key_of(im[4]) == m["key"])]
            if not todo:
                continue
            print(f"  [{run}] {len(todo)} pictures")
            t0 = time.time()
            n_model = 0

            for start in range(0, len(todo), CHUNK):
                chunk = todo[start:start + CHUNK]
                by_path = {im[0]: im for im in chunk}
                seen = set()

                try:
                    for result in m["model"].predict(source=[im[0] for im in chunk], stream=True,
                                                     batch=BATCH, device=DEVICE, verbose=False):
                        info = by_path.get(result.path)
                        if info is None:
                            continue
                        save_prediction(run, info, result)
                        seen.add(result.path)
                        n_model += 1
                except KeyboardInterrupt:
                    raise
                except Exception as batch_error:
                    print(f"  batch error ({batch_error}); retrying the rest one by one")

                # Retry images the batch did not return (unreadable image or batch failure).
                for im in chunk:
                    if im[0] in seen:
                        continue
                    try:
                        result = m["model"].predict(source=im[0], device=DEVICE, verbose=False)[0]
                        save_prediction(run, im, result)
                        n_model += 1
                    except KeyboardInterrupt:
                        raise
                    except Exception as image_error:
                        errors += 1
                        print(f"  ERROR IMAGE: {im[3]} ({image_error})")

                os.fsync(csv_file.fileno())
                rate = n_model / max(time.time() - t0, 1e-9)
                print(f"  {run}: {n_model}/{len(todo)} done ({rate:.1f} pictures/s)")
            jsc_saved += n_model
        print(f"JSC {jsc}: saved {jsc_saved} predictions this run")

except KeyboardInterrupt:
    print("\nStopped by user. Predictions saved so far are in the master CSV; run again to resume.")

finally:
    csv_file.flush()
    csv_file.close()


# ============================================================
# BUILD THE PER-MODEL CSVs, THE WIDE CSV AND THE NO-MODEL REPORT
# ============================================================

df = pd.read_csv(MASTER_CSV, on_bad_lines="skip")

if not df.empty:
    for parameter, parameter_df in df.groupby("Parameter"):
        parameter_output_dir = os.path.join(OUTPUT_ROOT, parameter)
        os.makedirs(parameter_output_dir, exist_ok=True)
        parameter_df.to_csv(os.path.join(parameter_output_dir, "predictions.csv"), index=False)
    print("Saved one predictions.csv per model under", OUTPUT_ROOT)

    by_jsc_root = os.path.join(OUTPUT_ROOT, "by_jsc")
    for index, (jsc, jsc_df) in enumerate(df.groupby("JSC", dropna=False), start=1):
        jsc_name = str(jsc).strip() if pd.notna(jsc) else "Unknown"
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", jsc_name).strip(" .") or "Unknown"
        jsc_output_dir = os.path.join(by_jsc_root, f"{index:04d}_{safe_name[:80]}")
        os.makedirs(jsc_output_dir, exist_ok=True)
        jsc_df.to_csv(os.path.join(jsc_output_dir, "predictions.csv"), index=False)
    print("Saved one predictions.csv per JSC under", by_jsc_root)

    wide = df.pivot_table(index=["JSC", "FileName", "RelativePath"], columns="Parameter",
                          values=["PredictedClass", "Confidence"], aggfunc="first")
    wide.columns = [f"{param}_{metric}" for metric, param in wide.columns]
    wide = wide.reset_index()
    wide.to_csv(os.path.join(OUTPUT_ROOT, "audit_all_yolo_predictions_reshape.csv"), index=False)
    print("Saved:", os.path.join(OUTPUT_ROOT, "audit_all_yolo_predictions_reshape.csv"))

if no_model_images:
    nm = pd.DataFrame(sorted(no_model_images.items(), key=lambda kv: -kv[1]),
                      columns=["FolderParameter", "Pictures"])
    nm.to_csv(os.path.join(OUTPUT_ROOT, "pictures_without_a_model.csv"), index=False)


# ============================================================
# COMPLETE
# ============================================================

print("\n============================================")
print("PREDICTION COMPLETE")
print("============================================")
print("Models used:", len(loaded))
print("Images:", len(images))
print("Predictions saved this run:", saved_this_run)
print("Predictions in master CSV:", len(df))
print("Image errors:", errors)
if no_model_images:
    print(f"Pictures whose parameter has no model: {sum(no_model_images.values())} "
          f"(see pictures_without_a_model.csv)")
print("Master CSV:", MASTER_CSV)
print("============================================")
