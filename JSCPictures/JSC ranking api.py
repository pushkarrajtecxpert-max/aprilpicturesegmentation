"""
JSC parameter + ranking API
===========================
POST /predict   (multipart/form-data)
    jsc     : str   e.g. "Kanpur"
    domain  : str   e.g. "Cleanliness & Hygiene"
    param   : str   e.g. "Floor (Cleaning)"
    picture : file

What happens
  1. Parameter prediction:
       server_predict_segementation_parameter_resnet_ranking.py --portal-predict
       (YOLO segmentation -> parameter, restricted to `domain`)
  2. Ranking prediction:
       jsc_audit_classify_predict_from_pt_list.py
       The script is batch-oriented (walks IMAGE_DIR/<JSC>/<Domain>/<Parameter>/file),
       so the API builds that folder layout for ONE picture in a temp folder and
       hands it a temp copy of the model list that contains only the model of `param`.
       Result: one YOLO classifier is loaded instead of ~40.
  3. Segment: PredictedClass (e.g. "Dirty") + param -> Positive / Negative / Neutral
       using PositiveNegativeRanking.csv (Parameter_Name + Rating_Name -> Observation_Type).

Run
    pip install fastapi uvicorn python-multipart pandas pillow
    uvicorn jsc_ranking_api:app --host 0.0.0.0 --port 8010
(use the same Python environment that has ultralytics / torch / resnet_rating)
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

# --------------------------------------------------------------------------- #
# CONFIG  (every value can be overridden with an environment variable)
# --------------------------------------------------------------------------- #
BASE = Path(r"D:\aprilpicturesegmentation\JSCPictures")

PARAM_SCRIPT = Path(os.environ.get(
    "PARAM_SCRIPT", BASE / "server_predict_segementation_parameter_resnet_ranking.py"))
RANK_SCRIPT = Path(os.environ.get(
    "RANK_SCRIPT", BASE / "jsc_audit_classify_predict_from_pt_list.py"))
POS_NEG_CSV = Path(os.environ.get(
    "POS_NEG_CSV",
    BASE / "JSCPictures" / "sorted_by_jsc" / "yolo_predictions" / "PositiveNegativeRanking.csv"))

# Same model list the ranking script uses by default.
PT_LIST_CSV = Path(os.environ.get("PT_LIST_CSV", BASE / "pt_files_list_run_model.csv"))

# Folder holding resnet_rating.py (imported by the parameter script).
RESNET_DIR = os.environ.get("RESNET_DIR", r"D:\Sachin\Sep-2026_Resnet")

PYTHON = os.environ.get("PYTHON_EXE", sys.executable)
SCRIPT_TIMEOUT = int(os.environ.get("SCRIPT_TIMEOUT", "600"))      # seconds
MAX_CONCURRENT_REQUESTS = int(os.environ.get("MAX_CONCURRENT_REQUESTS", "1"))

# Must mirror the constants inside the ranking script.
WEIGHTS_FILE = "best.pt"
EXCLUDE_RUNS = ["all_categories", "all_parameter", "_split_model"]
RUN_YES = {"yes", "y", "true", "1", "run"}

app = FastAPI(title="JSC Parameter + Ranking API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_slots = threading.Semaphore(MAX_CONCURRENT_REQUESTS)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def key_of(name) -> str:
    """Same normalisation as the ranking script: 'Floor Marble/Tiles' == 'Floor Marble_Tiles'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip(" .") or "x"


def read_csv_any(path: Path, **kw) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "cp1252", "utf-16"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except (UnicodeError, UnicodeDecodeError) as e:
            last = e
    raise HTTPException(500, f"Cannot decode {path}: {last}")


def run_python(script: Path, args: list, env_extra: dict, label: str) -> str:
    if not script.exists():
        raise HTTPException(500, f"{label}: script not found: {script}")
    env = os.environ.copy()
    env.update(env_extra)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            [PYTHON, str(script), *args],
            cwd=str(script.parent), env=env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=SCRIPT_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"{label} timed out after {SCRIPT_TIMEOUT}s")
    if proc.returncode != 0:
        raise HTTPException(500, f"{label} failed: {(proc.stderr or proc.stdout)[-1500:]}")
    return proc.stdout


# --------------------------------------------------------------------------- #
# Step 1 - parameter prediction
# --------------------------------------------------------------------------- #
def predict_parameter(image_path: Path, domain: str) -> list:
    args = ["--portal-predict", "--image-path", str(image_path)]
    if domain:
        args += ["--domain", domain]

    extra = {}
    if RESNET_DIR and os.path.isdir(RESNET_DIR):
        extra["PYTHONPATH"] = RESNET_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")

    out = run_python(PARAM_SCRIPT, args, extra, "parameter script")
    for line in out.splitlines():
        if line.startswith("PORTAL_PREDICTION_JSON:"):
            return json.loads(line.split(":", 1)[1])
    raise HTTPException(500, "parameter script printed no PORTAL_PREDICTION_JSON line")


# --------------------------------------------------------------------------- #
# Step 2 - ranking prediction
# --------------------------------------------------------------------------- #
def _model_rows_for_param(param: str) -> pd.DataFrame:
    """Rows of the model list (marked 'run model') whose model matches `param`."""
    df = read_csv_any(PT_LIST_CSV)
    if "FullName" not in df.columns:
        raise HTTPException(500, f"'FullName' column missing in {PT_LIST_CSV}")
    run_col = next((c for c in df.columns if str(c).strip().lower() == "run model"), None)
    if run_col is None:
        raise HTTPException(500, f"'run model' column missing in {PT_LIST_CSV}")

    flag = df[run_col].fillna("").astype(str).str.strip().str.lower()
    df = df[flag.isin(RUN_YES)]

    keep = []
    for idx, full in df["FullName"].dropna().astype(str).items():
        if os.path.basename(full).lower() != WEIGHTS_FILE:
            continue
        run = os.path.basename(os.path.dirname(os.path.dirname(full)))   # <run>\weights\best.pt
        if any(x.lower() in run.lower() for x in EXCLUDE_RUNS):
            continue
        if key_of(re.sub(r"_model$", "", run)) == key_of(param):
            keep.append(idx)
    return df.loc[keep]


def predict_ranking(image_path: Path, jsc: str, domain: str, param: str, work: Path) -> dict:
    rows = _model_rows_for_param(param)
    if rows.empty:
        return {"error": f"no ranking model marked 'run model' for parameter '{param}'"}

    image_dir = work / "images"
    out_dir = work / "out"
    target = image_dir / safe_name(jsc) / safe_name(domain or "Domain") / safe_name(param)
    target.mkdir(parents=True)
    shutil.copy(image_path, target / "picture.jpg")

    pt_csv = work / "pt_list_one_model.csv"
    rows.to_csv(pt_csv, index=False, encoding="utf-8-sig")

    run_python(RANK_SCRIPT, [], {
        "PT_LIST_CSV": str(pt_csv),
        "IMAGE_DIR": str(image_dir),
        "OUTPUT_ROOT": str(out_dir),
        "JSC_FILTER": "",
    }, "ranking script")

    master = out_dir / "audit_all_yolo_predictions.csv"
    if not master.exists():
        raise HTTPException(500, "ranking script produced no audit_all_yolo_predictions.csv")
    with open(master, newline="", encoding="utf-8") as f:
        result_rows = list(csv.DictReader(f))
    if not result_rows:
        return {"error": "ranking script produced no prediction for this picture"}

    r = result_rows[0]
    return {
        "model": r["Parameter"],
        "predicted_class": r["PredictedClass"],
        "confidence": float(r["Confidence"]),          # percent, as written by the script
    }


# --------------------------------------------------------------------------- #
# Step 3 - Positive / Negative from PositiveNegativeRanking.csv
# --------------------------------------------------------------------------- #
def classify_ranking(param: str, predicted_class: str) -> dict:
    if not POS_NEG_CSV.exists():
        raise HTTPException(500, f"CSV not found: {POS_NEG_CSV}")
    df = read_csv_any(POS_NEG_CSV, dtype=str, keep_default_na=False)

    pk, ck = key_of(param), key_of(predicted_class)
    specific, generic = None, []
    for _, r in df.iterrows():
        if key_of(r["Rating_Name"]) != ck:
            continue
        name = r["Parameter_Name"].strip()
        if name and name.upper() != "NULL":
            if key_of(name) == pk and specific is None:
                specific = r
        else:
            generic.append(r)

    if specific is not None:
        row, source = specific, "parameter"
    elif generic and len({g["Observation_Type"] for g in generic}) == 1:
        row, source = generic[0], "generic"       # same label for every generic row
    else:
        return {"segment": "Unknown", "source": None}

    return {
        "segment": row["Observation_Type"],        # Positive / Negative / Neutral
        "source": source,
        "rating_name": row["Rating_Name"],
        "rating_detail_code": row["Rating_Detail_Code"],
        "normalized_scoring": row["Normalized_scoring"],
    }


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #
@app.post("/predict")
def predict(
    jsc: str = Form(...),
    domain: str = Form(...),
    param: str = Form(...),
    picture: UploadFile = File(...),
):
    work = Path(tempfile.mkdtemp(prefix="jsc_api_"))
    try:
        # Normalise the upload once so both scripts get a clean RGB .jpg.
        try:
            img = ImageOps.exif_transpose(Image.open(picture.file)).convert("RGB")
        except Exception:
            raise HTTPException(400, "picture is not a readable image")
        image_path = work / "input.jpg"
        img.save(image_path, quality=95)

        with _slots:
            param_for_ranking = param.strip()
            if param_for_ranking:
                # independent steps -> run side by side
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_param = pool.submit(predict_parameter, image_path, domain.strip())
                    f_rank = pool.submit(predict_ranking, image_path, jsc, domain.strip(),
                                         param_for_ranking, work / "rank")
                    top3 = f_param.result()
                    ranking = f_rank.result()
            else:
                top3 = predict_parameter(image_path, domain.strip())
                param_for_ranking = top3[0]["parameter"] if top3 else ""
                ranking = (predict_ranking(image_path, jsc, domain.strip(),
                                           param_for_ranking, work / "rank")
                           if param_for_ranking else {"error": "no parameter predicted"})

        top = top3[0] if top3 else {}
        segment = (classify_ranking(param_for_ranking, ranking["predicted_class"])
                   if "predicted_class" in ranking else {"segment": "Unknown", "source": None})

        return {
            "jsc": jsc,
            "domain": domain,
            "param": param,
            "parameter_prediction": {
                "predicted_parameter": top.get("parameter"),
                "predicted_domain": top.get("domain"),
                "parameter_confidence": top.get("parameter_confidence"),
                "matches_input_param": (key_of(top.get("parameter", "")) == key_of(param)
                                        if top else None),
                "input_param_in_top3": any(key_of(t["parameter"]) == key_of(param) for t in top3),
                "top3": top3,
            },
            "ranking_prediction": ranking,
            "segment": segment["segment"],
            "segment_detail": segment,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.get("/models")
def models():
    """Which ranking models the API can use (rows marked 'run model' in the model list)."""
    df = read_csv_any(PT_LIST_CSV)
    run_col = next(c for c in df.columns if str(c).strip().lower() == "run model")
    flag = df[run_col].fillna("").astype(str).str.strip().str.lower()
    names = sorted({os.path.basename(os.path.dirname(os.path.dirname(p)))
                    for p in df[flag.isin(RUN_YES)]["FullName"].dropna().astype(str)
                    if os.path.basename(p).lower() == WEIGHTS_FILE})
    return {"count": len(names), "models": names}


@app.get("/health")
def health():
    return {
        "param_script": PARAM_SCRIPT.exists(),
        "rank_script": RANK_SCRIPT.exists(),
        "pt_list_csv": PT_LIST_CSV.exists(),
        "pos_neg_csv": POS_NEG_CSV.exists(),
        "resnet_dir": os.path.isdir(RESNET_DIR),
    }