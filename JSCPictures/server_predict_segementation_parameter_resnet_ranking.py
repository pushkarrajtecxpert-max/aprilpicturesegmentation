import csv
import io
import json
import os

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from ultralytics import YOLO

# ResNet-50 rating models from D:\Sachin\Sep-2026_Resnet
from resnet_rating import predict_rating_for_parameter, preload_all

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- SEGMENTATION MODEL (YOLO) --------
SEGMENTATION_MODEL_PATH = os.environ.get(
    "PARAMETER_SEGMENTATION_MODEL_PATH",
    "D:\\Sachin\\all_parameter_new\\weights\\seg-best.pt",
)
segmentation_model = YOLO(SEGMENTATION_MODEL_PATH)

# -------- PARAMETER -> DOMAIN LIST (CSV) --------
PARAMETER_ACTIVE_CSV = os.environ.get(
    "PARAMETER_ACTIVE_CSV",
    r"D:\SeptemberPictures\parameteractive (1)_csv.csv",
)

# -------- OBJECT -> PARAMETER MAPPING --------
# The domain in each tuple is only a fallback now; the real domain of each
# parameter comes from the CSV above (see PARAMETER_DOMAINS below).
OBJECT_TO_PARAMETERS = {
    "Bin": [("Bin", "Cleanliness & Hygiene", 1.0)],
    "Bleaching Powder": [("Bleaching Powder", "Material", 1.0)],
    "Board": [("JSC Name & Code Plate / Board", "Compliance & Governance", 1.0)],
    "Broom": [("Broom", "Material", 1.0)],
    "Bulb": [("Light Fixture", "Electricity", 1.0)],
    "Door": [
        ("Door (Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "Door Bolt": [("Bolting", "WC Doors, Gates & Bolting", 1.0)],
    "Door Handle": [("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)],
    "Door Lock": [("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)],
    "Drainage chamber": [
        ("Drainage (Chamber)", "Disposal - Drainage & Chambers", 1.0),
        ("Manhole Cover & Chamber", "Disposal - Drainage & Chambers", 1.0),
    ],
    "Duster": [("Duster", "Material", 1.0)],
    "Electric Panel": [
        ("Electric Panel", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0),
    ],
    "ElectricityMeter": [("Power supply", "Electricity", 1.0)],
    "Entrance Gate": [("Entrance Gate", "WC Doors, Gates & Bolting", 1.0)],
    "Fan": [
        ("Fan", "Electricity", 1.0),
        ("Ventilation", "Adequate Ventilation Facility", 1.0),
    ],
    "Floor": [
        ("Floor (Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("Floor Marble/Tiles", "Civil Repair & Maintenance", 1.0),
        ("Drainage (Slope)", "Disposal - Drainage & Chambers", 1.0),
    ],
    "Mirror": [
        ("Mirror", "Civil Repair & Maintenance", 1.0),
        ("Mirror Cleanliness", "Cleanliness & Hygiene", 1.0),
    ],
    "Pipe": [
        ("Drainage (Pipe)", "Disposal - Drainage & Chambers", 1.0),
        ("Rain Water Pipe", "Water Supply & Arrangements", 1.0),
        ("Wiring & Piping", "Electricity", 1.0),
    ],
    "Pump & Moter": [("Pump & Moter", "Electricity", 1.0)],
    "Signage Visibility": [("Signage Visibility", "Core Operational Standards", 1.0)],
    "Switches and Board": [
        ("Switches and Board", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0),
    ],
    "Tap": [
        ("Tap", "Water Supply & Arrangements", 1.0),
        ("Water Supply", "Water Supply & Arrangements", 1.0),
    ],
    "Toilet Brush": [("Toilet Cleaner (Harpic)", "Material", 1.0)],
    "Tube Light": [("Light Fixture", "Electricity", 1.0)],
    "Urinal": [
        ("Urinal Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("Urinal Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "WC Cleanliness": [
        ("WC Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "Wall": [
        ("Wall Finish (Plaster/Other)", "Civil Repair & Maintenance", 1.0),
        ("Paint ( wall,door, window etc.)", "Civil Repair & Maintenance", 1.0),
    ],
    "Wall Tile": [
        ("Wall (Tile Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("Wall Tiles", "Civil Repair & Maintenance", 1.0),
    ],
    "Wash Basin": [
        ("Wash Basin", "Cleanliness & Hygiene", 1.0),
        ("Wash Basin", "Civil Repair & Maintenance", 1.0),
        ("Handwash", "Material", 1.0),
    ],
    "Water Supply": [
        ("Water Supply", "Water Supply & Arrangements", 1.0),
        ("Water Meter", "Water Supply & Arrangements", 1.0),
    ],
    "Water Tank Connection": [("Water Tank Connection", "Water Supply & Arrangements", 1.0)],
    "Wiper": [("Wiper", "Material", 1.0)],
}


def normalize_text(s):
    if not s:
        return ""
    s = str(s).strip().lower()
    s = s.replace("&", "and")
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(s.split())


# ============================================================
# PARAMETER -> DOMAIN(S)
# ============================================================

def _read_csv_rows(path):
    # The file contains a Windows-1252 en dash ("Disposal – Drainage & Chambers"),
    # so UTF-8 fails and cp1252 is the right fallback.
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            with open(path, newline="", encoding=enc) as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def _add_domain(table, parameter, domain):
    key = normalize_text(parameter)
    domain = " ".join(str(domain).split())  # collapse stray double spaces
    if not key or not domain:
        return
    domains = table.setdefault(key, [])
    if normalize_text(domain) not in {normalize_text(d) for d in domains}:
        domains.append(domain)


def load_parameter_domains(csv_path):
    """normalize_text(parameter) -> [domain, ...]  (a parameter can have several domains,
    e.g. Wash Basin is under both 'Cleanliness & Hygiene' and 'Civil Repair & Maintenance')."""
    # 1) fallback: domains hard-coded in OBJECT_TO_PARAMETERS
    table = {}
    for entries in OBJECT_TO_PARAMETERS.values():
        for param, param_domain, _prior in entries:
            _add_domain(table, param, param_domain)

    # 2) CSV overrides the fallback for every parameter it lists
    if not os.path.exists(csv_path):
        print(f"WARNING: parameter/domain CSV not found: {csv_path} "
              f"-> using domains hard-coded in OBJECT_TO_PARAMETERS")
        return table

    from_csv = {}
    for row in _read_csv_rows(csv_path):
        row = {(k or "").strip().lstrip("\ufeff"): v for k, v in row.items()}
        _add_domain(from_csv, row.get("Parameter"), row.get("DomainName"))

    table.update(from_csv)
    print(f"Loaded domains for {len(from_csv)} parameter(s) from {csv_path}")
    return table


PARAMETER_DOMAINS = load_parameter_domains(PARAMETER_ACTIVE_CSV)


def get_parameter_domains(parameter):
    return PARAMETER_DOMAINS.get(normalize_text(parameter), [])


def pick_domain(parameter, domain_norm=""):
    """The requested domain if the parameter belongs to it, else the parameter's first domain."""
    domains = get_parameter_domains(parameter)
    if domain_norm:
        for d in domains:
            if normalize_text(d) == domain_norm:
                return d
    return domains[0] if domains else None


# -------- SEGMENTATION --------
def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(
        source=image_np, conf=conf, imgsz=imgsz, verbose=False, save=False
    )
    if not results:
        return []
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    names = segmentation_model.names
    preds = [(names[int(b.cls.item())], float(b.conf.item())) for b in r.boxes]
    return sorted(preds, key=lambda x: x[1], reverse=True)


# -------- OBJECTS -> PARAMETERS --------
def map_to_parameters(object_preds, domain=None, topk=3):
    if not object_preds:
        return []
    domain_norm = normalize_text(domain) if domain else ""

    candidates = []
    for obj_name, obj_conf in object_preds:
        for param, _fallback_domain, prior in OBJECT_TO_PARAMETERS.get(obj_name, []):
            candidates.append({
                "parameter": param,
                "score": float(obj_conf) * float(prior),
            })
    if not candidates:
        return []

    if domain_norm:
        # keep parameters whose CSV domain list contains the requested domain
        in_domain = [
            c for c in candidates
            if domain_norm in {normalize_text(d) for d in get_parameter_domains(c["parameter"])}
        ]
        if in_domain:  # fall back to domain-blind if nothing matches
            candidates = in_domain

    best = {}
    for c in candidates:
        p = c["parameter"]
        if p not in best or c["score"] > best[p]["score"]:
            best[p] = c

    ranked = sorted(best.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:topk]


# -------- FULL PIPELINE (segmentation -> parameter -> ResNet rating) --------
def predict_image(image_np, domain=None):
    domain_norm = normalize_text(domain) if domain else ""
    object_preds = run_segmentation(image_np)
    top_params = map_to_parameters(object_preds, domain=domain, topk=3)

    top3 = []
    for item in top_params:
        rating, r_conf = predict_rating_for_parameter(item["parameter"], image_np)
        p_conf = float(item["score"])
        top3.append({
            "parameter": item["parameter"],
            "domain": pick_domain(item["parameter"], domain_norm),
            "parameter_confidence": round(p_conf, 4),
            "rating": rating,
            "rating_confidence": round(r_conf, 4) if r_conf is not None else None,
            "ranking_score": round(p_conf * r_conf, 4) if r_conf is not None else None,
        })
    return top3


# -------- API Endpoint --------
@app.post("/predict")
def predict(file: UploadFile = File(...), domain: str = Form(None)):
    contents = file.file.read()
    image = Image.open(io.BytesIO(contents))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image_np = np.array(image)

    top3 = predict_image(image_np, domain)
    top = top3[0] if top3 else None

    return {
        "predicted_parameter": top["parameter"] if top else None,
        "predicted_domain": top["domain"] if top else None,
        "parameter_confidence": top["parameter_confidence"] if top else None,
        "predicted_rating": top["rating"] if top else None,
        "rating_confidence": top["rating_confidence"] if top else None,
        "ranking_score": top["ranking_score"] if top else None,
        "top3": top3,
    }


# -------- Health Check --------
@app.get("/")
def home():
    return {"message": "Segmentation + ResNet Prediction API is running"}


# Load all ResNet rating models once at startup (prints each model and its classes)
preload_all()


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--portal-predict", action="store_true")
    parser.add_argument("--image-path")
    parser.add_argument("--domain")
    args = parser.parse_args()

    if args.portal_predict:
        if not args.image_path:
            parser.error("--image-path is required with --portal-predict")
        image = Image.open(args.image_path)
        image = ImageOps.exif_transpose(image).convert("RGB")
        predictions = predict_image(np.array(image), args.domain)
        print(f"PORTAL_PREDICTION_JSON:{json.dumps(predictions, ensure_ascii=False)}", flush=True)
    else:
        print("=" * 60)
        print("Loading Segmentation Prediction Server...")
        print("=" * 60)
        uvicorn.run(app, host="127.0.0.1", port=8000)