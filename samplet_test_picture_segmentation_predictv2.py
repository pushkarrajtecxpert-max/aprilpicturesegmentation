#from fastapi import FastAPI, UploadFile, File, Form
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
import os

#app = FastAPI()

# -------- BASE PATH --------
BASE_PATH = "D:/top_accuracy_training_segmentation/runs/segment"

# -------- LOAD SEGMENTATION MODEL --------
segmentation_model = YOLO(f"{BASE_PATH}/all_parameter_new/weights/seg-best.pt")

# -------- DICTIONARIES --------
rating_models = {}

# -------- PARAMETER -> ACTUAL RATING FOLDER --------
PARAMETER_TO_FOLDER = {
    "Bin": "Bin_model",
    "Bleaching Powder": None,
    "JSC Name & Code Plate / Board": None,
    "Broom": None,
    "Light Fixture": "Light Fixture_model",
    "Door (Cleaning)": "Door (Cleaning)_model",
    "WC Condition": "WC Condition_model",
    "Bolting": "Bolting_model",
    "Door & Door Lock": "Door & Door Lock_model",
    "Drainage (Chamber)": "Drainage (Chamber)_model",
    "Manhole Cover & Chamber": "Manhole Cover & Chamber_model",
    "Duster": None,
    "Electric Panel": "Electric Panel_model",
    "Power supply": "Power supply_model",
    "Entrance Gate": "Entrance Gate_model",
    "Fan": "Fan_model",
    "Floor (Cleaning)": "Floor (Cleaning)_model",
    "Floor Marble/Tiles": "Floor Marble_Tiles_model",
    "Drainage (Slope)": "Drainage (Slope)_model",
    "Mirror": "Mirror_model",
    "Mirror Cleanliness": "Mirror Cleanliness_model",
    "Drainage (Pipe)": "Drainage (Pipe)_model",
    "Rain Water Pipe": "Rain Water Pipe_model",
    "Wiring & Piping": None,
    "Pump & Moter": "Pump & Moter_model",
    "Signage Visibility": "Signage Visibility_model",
    "Switches and Board": "Switches and Board_model",
    "Tap": "Tap_model",
    "Water Supply": "Water Supply_model",
    "Toilet Cleaner (Harpic)": "Toilet Cleaner (Harpic)_model",
    "Urinal Condition": "Urinal Condition_model",
    "Urinal Cleanliness": "Urinal Cleanliness_model",
    "WC Cleanliness": "WC Cleanliness_model",
    "Wall (Tile Cleaning)": "Wall (Tile Cleaning)_model",
    "Wall Finish (Plaster/Other)": "Wall Finish (Plaster_Other)_model",
    "Paint ( wall,door, window etc.)": None,
    "Wall Tiles": "Wall Tiles_model",
    "Wash Basin": "Wash Basin_model",
    "Handwash": None,
    "Water Meter": None,
    "Water Tank Connection": "Water Tank Connection_model",
    "Wiper": None,
    "Ventilation": None,
}

# -------- GET RATING MODEL --------
def get_rating_model(parameter):
    if not parameter:
        return None

    folder_name = PARAMETER_TO_FOLDER.get(parameter)
    if not folder_name:
        print(f"Rating folder mapping not found for parameter: {parameter}")
        return None

    model_path = f"{BASE_PATH}/{folder_name}/weights/best.pt"

    if not os.path.exists(model_path):
        print(f"Model not found for parameter: {parameter} at {model_path}")
        return None

    if parameter not in rating_models:
        rating_models[parameter] = YOLO(model_path)

    return rating_models[parameter]

# -------- OBJECT -> PARAMETER MAPPING --------
# -------- OBJECT -> PARAMETER MAPPING --------
OBJECT_TO_PARAMETERS = {
    "Bin": [
        ("Bin", "Cleanliness & Hygiene", 1.0)
    ],

    "Bleaching Powder": [
        ("Bleaching Powder", "Material", 1.0)
    ],

    "Board": [
        ("JSC Name & Code Plate / Board", "Compliance & Governance", 1.0)
    ],

    "Broom": [
        ("Broom", "Material", 1.0)
    ],

    "Bulb": [
        ("Light Fixture", "Electricity", 1.0)
    ],

    "Door": [
        ("Door (Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0)
    ],

    "Door Bolt": [
        ("Bolting", "WC Doors, Gates & Bolting", 1.0)
    ],

    "Door Handle": [
        ("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)
    ],

    "Door Lock": [
        ("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)
    ],

    "Drainage chamber": [
        ("Drainage (Chamber)", "Disposal - Drainage & Chambers", 1.0),
        ("Manhole Cover & Chamber", "Disposal - Drainage & Chambers", 1.0)
    ],

    "Duster": [
        ("Duster", "Material", 1.0)
    ],

    "Electric Panel": [
        ("Electric Panel", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0)
    ],

    "ElectricityMeter": [
        ("Power supply", "Electricity", 1.0)
    ],

    "Entrance Gate": [
        ("Entrance Gate", "WC Doors, Gates & Bolting", 1.0)
    ],

    "Fan": [
        ("Fan", "Electricity", 1.0),
        ("Ventilation", "Adequate Ventilation Facility", 1.0)
    ],

    "Floor": [
    ("Floor (Cleaning)", "Cleanliness & Hygiene", 1.0),
    ("Floor Marble/Tiles", "Civil Repair & Maintenance", 1.0),
    ("Drainage (Slope)", "Disposal - Drainage & Chambers", 1.0)
    ],

    "Mirror": [
        ("Mirror", "Civil Repair & Maintenance", 1.0),
        ("Mirror Cleanliness", "Cleanliness & Hygiene", 1.0)
    ],

    "Pipe": [
        ("Drainage (Pipe)", "Disposal - Drainage & Chambers", 1.0),
        ("Rain Water Pipe", "Water Supply & Arrangements", 1.0),
        ("Wiring & Piping", "Electricity", 1.0)
    ],

    "Pump & Moter": [
        ("Pump & Moter", "Electricity", 1.0)
    ],

    "Signage Visibility": [
        ("Signage Visibility", "Core Operational Standards", 1.0)
    ],

    "Switches and Board": [
        ("Switches and Board", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0)
    ],

    "Tap": [
        ("Tap", "Water Supply & Arrangements", 1.0),
        ("Water Supply", "Water Supply & Arrangements", 1.0)
    ],

    "Toilet Brush": [
        ("Toilet Cleaner (Harpic)", "Material", 1.0)
    ],

    "Tube Light": [
        ("Light Fixture", "Electricity", 1.0)
    ],

    "Urinal": [
        ("Urinal Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("Urinal Condition", "Civil Repair & Maintenance", 1.0)
    ],

    "WC Cleanliness": [
        ("WC Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0)
    ],

    "Wall": [
        ("Wall Finish (Plaster/Other)", "Civil Repair & Maintenance", 1.0),
        ("Paint ( wall,door, window etc.)", "Civil Repair & Maintenance", 1.0)
    ],

    "Wall Tile": [
        ("Wall (Tile Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("Wall Tiles", "Civil Repair & Maintenance", 1.0)
    ],

    "Wash Basin": [
        ("Wash Basin", "Cleanliness & Hygiene", 1.0),
        ("Wash Basin", "Civil Repair & Maintenance", 1.0),
        ("Handwash", "Material", 1.0)
    ],

    "Water Supply": [
        ("Water Supply", "Water Supply & Arrangements", 1.0),
        ("Water Meter", "Water Supply & Arrangements", 1.0)
    ],

    "Water Tank Connection": [
        ("Water Tank Connection", "Water Supply & Arrangements", 1.0)
    ],

    "Wiper": [
        ("Wiper", "Material", 1.0)
    ],
}

def normalize_text(s):
    if not s:
        return ""
    s = str(s).strip().lower()
    s = s.replace("&", "and")
    s = s.replace("–", "-").replace("—", "-")
    return " ".join(s.split())

# -------- SEGMENTATION PREDICTION --------
def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(source=image_np, conf=conf, imgsz=imgsz, verbose=False)

    if not results:
        return []

    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []

    names = segmentation_model.names
    preds = []
    for box in r.boxes:
        cls_id = int(box.cls.item())
        conf_val = float(box.conf.item())
        cls_name = names[cls_id] if isinstance(names, dict) else names[cls_id]
        preds.append((cls_name, conf_val))

    return sorted(preds, key=lambda x: x[1], reverse=True)


# -------- MAP OBJECTS -> PARAMETER --------
def map_to_parameter(object_preds, domain):
    if not object_preds:
        return None, None

    domain_norm = normalize_text(domain) if domain else ""
    all_candidates = []

    for obj_name, obj_conf in object_preds:
        candidates = OBJECT_TO_PARAMETERS.get(obj_name, [])
        for param, param_domain, prior in candidates:
            all_candidates.append({
                "parameter": param,
                "domain": param_domain,
                "score": float(obj_conf) * float(prior),
                "object": obj_name,
                "object_conf": float(obj_conf),
            })

    if not all_candidates:
        return None, None

    if domain_norm:
        domain_candidates = [
            c for c in all_candidates
            if normalize_text(c["domain"]) == domain_norm
        ]
        if not domain_candidates:
            return None, None
        all_candidates = domain_candidates

    best_by_parameter = {}
    for c in all_candidates:
        param = c["parameter"]
        if param not in best_by_parameter or c["score"] > best_by_parameter[param]["score"]:
            best_by_parameter[param] = c

    final_candidates = list(best_by_parameter.values())
    if not final_candidates:
        return None, None

    final_candidates.sort(key=lambda x: x["score"], reverse=True)
    best = final_candidates[0]

    return best["parameter"], best["score"]

# -------- MAIN PREDICTION FUNCTION --------
def predict_image(image_np, domain):
    object_preds = run_segmentation(image_np)
    parameter, param_conf = map_to_parameter(object_preds, domain)

    rating_model = get_rating_model(parameter)

    if rating_model is None:
        rating = None
        rating_conf = None
    else:
        rating_result = rating_model(image_np)
        rating_probs = rating_result[0].probs
        rating = rating_result[0].names[rating_probs.top1]
        rating_conf = float(rating_probs.top1conf)

    ranking_score = rating_conf if rating_conf is not None else None

    return (
        parameter,
        param_conf,
        rating,
        rating_conf,
        ranking_score
    )
import os
import pandas as pd
from PIL import Image
import numpy as np

# Folder containing images
IMAGE_FOLDER = r"D:\pictures_ai_sample2 - Copy\tests_pictures_sample"

results = []

supported = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

for file in os.listdir(IMAGE_FOLDER):

    if not file.lower().endswith(supported):
        continue

    image_path = os.path.join(IMAGE_FOLDER, file)

    try:
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        parameter, p_conf, rating, r_conf, ranking = predict_image(
            image_np,
            domain=None
        )

        results.append({
            "Image": file,
            "Predicted_Parameter": parameter,
            "Parameter_Confidence": p_conf,
            "Predicted_Rating": rating,
            "Rating_Confidence": r_conf,
            "Ranking_Score": ranking
        })

        print(file, "Done")

    except Exception as e:

        results.append({
            "Image": file,
            "Predicted_Parameter": "",
            "Parameter_Confidence": "",
            "Predicted_Rating": "",
            "Rating_Confidence": "",
            "Ranking_Score": "",
            "Error": str(e)
        })

        print(file, e)

df = pd.DataFrame(results)

output_csv = r"D:\Junejuly2026\10000+images\10000+images\prediction_results_2_sep.csv"

df.to_csv(output_csv, index=False)

print()
print("CSV saved to:")
print(output_csv)
print("Total images:", len(df))