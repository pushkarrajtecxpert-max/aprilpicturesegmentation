import asyncio
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image, ImageOps
import numpy as np
import io
import os
import re
import csv
import traceback
import pyodbc
from urllib.parse import unquote, urlsplit

app = FastAPI()

# Lets the HTML portal (opened as a file or hosted on another address) call this API.
# For production, replace "*" with the portal's address, e.g. ["http://10.0.0.5:8080"].
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- BASE PATH --------
BASE_PATH = "D:\\Sachin\\"

# -------- SQL SERVER CONNECTION --------
# Recommended production approach:
# Create a Windows environment variable named TPM_SQL_CONN_STR,
# then restart the Windows service.
SQL_CONN_STR = os.getenv("TPM_SQL_CONN_STR", "")


def describe_sql_target():
    """Driver, server and database of the SQL connection (never the user or password)."""
    parts = {}
    for item in SQL_CONN_STR.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            parts[key.strip().lower()] = value.strip()

    source = (
        "TPM_SQL_CONN_STR environment variable"
        if os.getenv("TPM_SQL_CONN_STR")
        else "TPM_SQL_CONN_STR environment variable (not configured)"
    )
    return (
        f"driver={parts.get('driver')} server={parts.get('server')} "
        f"database={parts.get('database') or parts.get('initial catalog')} "
        f"(from {source})"
    )


# Shown once at start-up: confirms which database the API really connects to
# and which ODBC drivers exist on this machine.
print("SQL target:", describe_sql_target())
print("ODBC drivers installed:", pyodbc.drivers())

# -------- LOAD SEGMENTATION MODEL --------
segmentation_model = YOLO(
    f"{BASE_PATH}/all_parameter_new/weights/seg-best.pt"
)

# -------- RATING MODEL CACHE --------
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

# object -> list of:
# (parameter, section, category, domain, prior)
OBJECT_TO_PARAMETERS = {
    "Bin": [
        ("Bin", "Surface", "Sanitary Hygiene", "Cleanliness & Hygiene", 1.0),
    ],

    "Bleaching Powder": [
        ("Bleaching Powder", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Board": [
        (
            "JSC Name & Code Plate / Board",
            "Regulatory",
            "Statuary compliance",
            "Compliance & Governance",
            1.0,
        ),
    ],

    "Broom": [
        ("Broom", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Bulb": [
        (
            "Light Fixture",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Door": [
        (
            "Door (Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "WC Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Door Bolt": [
        (
            "Bolting",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Door Handle": [
        (
            "Door & Door Lock",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Door Lock": [
        (
            "Door & Door Lock",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Drainage chamber": [
        (
            "Drainage (Chamber)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
        (
            "Manhole Cover & Chamber",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
    ],

    "Duster": [
        ("Duster", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Electric Panel": [
        (
            "Electric Panel",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
    ],

    "ElectricityMeter": [
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
        (
            "Water Meter",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            0.18,
        ),
    ],

    "Entrance Gate": [
        (
            "Entrance Gate",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Fan": [
        (
            "Fan",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Ventilation",
            "Ventilation",
            "Ventilation",
            "Adequate Ventilation Facility",
            1.0,
        ),
    ],

    "Floor": [
        (
            "Floor (Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Floor Marble/Tiles",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Drainage (Slope)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
    ],

    "Mirror": [
        (
            "Mirror",
            "Accessories",
            "Sanitary Fixtures",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Mirror Cleanliness",
            "Surface",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
    ],

    "Pipe": [
        (
            "Drainage (Pipe)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
        (
            "Rain Water Pipe",
            "water fitting",
            "Plumbing & water fitting",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Wiring & Piping",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Pump & Moter": [
        (
            "Pump & Moter",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Signage Visibility": [
        (
            "Signage Visibility",
            "Access Route",
            "General external Issues",
            "Core Operational Standards",
            1.0,
        ),
    ],

    "Switches and Board": [
        (
            "Switches and Board",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
    ],

    "Tap": [
        (
            "Tap",
            "Water Fixtures",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Water Supply",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Toilet Brush": [
        (
            "Toilet Cleaner (Harpic)",
            "Toilet Care",
            "Cleaning Materials",
            "Material",
            1.0,
        ),
    ],

    "Tube Light": [
        (
            "Light Fixture",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Urinal": [
        (
            "Urinal Cleanliness",
            "Fixture Hygiene",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Urinal Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "WC Cleanliness": [
        (
            "WC Cleanliness",
            "Hygiene Care",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "WC Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Wall": [
        (
            "Wall (Tile Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            0.72,
        ),
        (
            "Wall Finish (Plaster/Other)",
            "Masonary & structure",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Paint ( wall,door, window etc.)",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Wall Tile": [
        (
            "Wall Tiles",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Wall (Tile Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
    ],

    "Wash Basin": [
        (
            "Wash Basin",
            "Basins",
            "Sanitary Fixtures",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Wash Basin",
            "Surface",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Handwash",
            "Reusable Items",
            "Cleaning Materials",
            "Material",
            1.0,
        ),
    ],

    "Water Supply": [
        (
            "Water Supply",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Water Meter",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Water Tank Connection": [
        (
            "Water Tank Connection",
            "Water Storage",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Wiper": [
        ("Wiper", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],
}

# -------- TEXT NORMALIZATION --------
def normalize_text(value):
    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("&", "and")
    value = value.replace("â€“", "-").replace("â€”", "-")

    return " ".join(value.split())

# -------- POSITIVE / NEGATIVE RATING TYPE --------
# PositiveNegativeRanking.csv maps (Parameter_Name, Rating_Name) -> Observation_Type
# (Positive / Negative / Neutral). Rows whose Parameter_Name is NULL are generic
# ratings (e.g. "Dirty") that are used only when no parameter-specific row exists.
# Put the CSV next to main.py, or set the POS_NEG_CSV environment variable.
POS_NEG_CSV = os.getenv(
    "POS_NEG_CSV",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "PositiveNegativeRanking.csv"
    )
)

_pos_neg_cache = {"mtime": None, "specific": {}, "generic": {}}


def key_of(value):
    """'Floor Marble/Tiles' and 'Floor Marble_Tiles' give the same key."""
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value or "").lower().replace("&", "and")
    )


def load_pos_neg_table():
    """Loads the CSV, and reloads it automatically if the file is edited."""
    try:
        mtime = os.path.getmtime(POS_NEG_CSV)
    except OSError:
        print(f"Positive/Negative CSV not found: {POS_NEG_CSV}")
        return _pos_neg_cache

    if _pos_neg_cache["mtime"] == mtime:
        return _pos_neg_cache

    rows = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(POS_NEG_CSV, newline="", encoding=encoding) as file:
                rows = list(csv.DictReader(file))
            break
        except UnicodeDecodeError:
            continue

    if rows is None:
        print(f"Could not decode Positive/Negative CSV: {POS_NEG_CSV}")
        return _pos_neg_cache

    specific = {}
    generic = {}

    for row in rows:
        rating_key = key_of(row.get("Rating_Name"))
        observation = (row.get("Observation_Type") or "").strip()

        if not rating_key or not observation:
            continue

        parameter_name = (row.get("Parameter_Name") or "").strip()

        if parameter_name and parameter_name.upper() != "NULL":
            specific.setdefault((key_of(parameter_name), rating_key), observation)
        else:
            generic.setdefault(rating_key, set()).add(observation)

    _pos_neg_cache.update(mtime=mtime, specific=specific, generic=generic)
    print(
        f"Loaded Positive/Negative CSV: {len(specific)} parameter-specific "
        f"and {len(generic)} generic rating(s)"
    )
    return _pos_neg_cache


def get_rating_type(parameter, rating):
    """
    Returns "Positive", "Negative" or "Neutral" for a predicted rating,
    "Unknown" if the CSV has no entry for it, or None if there is no rating.
    """
    if not parameter or not rating:
        return None

    table = load_pos_neg_table()
    rating_key = key_of(rating)

    observation = table["specific"].get((key_of(parameter), rating_key))
    if observation:
        return observation

    generic = table["generic"].get(rating_key)
    if generic and len(generic) == 1:
        return next(iter(generic))

    return "Unknown"

# -------- CHECK DATABASE FLAG --------
def get_parameter_prediction_applicability(parameter):
    """
    Checks the active parameter record in SQL Server.

    Returns:
        True  -> API should run AI prediction.
        False -> API should return Not applicable for prediction.
        None  -> No matching active Checklist_Name was found.

    Assumes column:
        IsPredictionApplicable BIT NOT NULL DEFAULT 1
    """
    if not parameter or not str(parameter).strip():
        return None

    query = """
        SELECT TOP 1 IsPredictionApplicable
        FROM dbo.TSPL_TP_Parameter_Master
        WHERE Status = ?
          AND LTRIM(RTRIM(Checklist_Name)) = LTRIM(RTRIM(?))
    """

    try:
        with pyodbc.connect(SQL_CONN_STR, timeout=10) as connection:
            cursor = connection.cursor()
            cursor.execute(query, ("Active", parameter))
            row = cursor.fetchone()

        if row is None:
            print(
                f"Active parameter not found in database: {parameter}"
            )
            return None

        return bool(row[0])

    except Exception as error:
        # Fail open: retain AI prediction if SQL is temporarily unavailable.
        # This avoids blocking all field users because of a database outage.
        print(
            f"Database check failed for parameter '{parameter}': {error}"
        )
        return None

# -------- GET / CACHE RATING MODEL --------
def get_rating_model(parameter):
    if not parameter:
        return None

    folder_name = PARAMETER_TO_FOLDER.get(parameter)

    if not folder_name:
        print(f"Rating folder mapping not found for parameter: {parameter}")
        return None

    model_path = f"{BASE_PATH}/{folder_name}/weights/best.pt"

    if not os.path.exists(model_path):
        print(
            f"Rating model not found for parameter: {parameter}. "
            f"Expected path: {model_path}"
        )
        return None

    if parameter not in rating_models:
        try:
            rating_models[parameter] = YOLO(model_path)
            print(f"Loaded rating model for: {parameter}")
        except Exception as error:
            print(
                f"Could not load rating model for '{parameter}' "
                f"from '{model_path}': {error}"
            )
            return None

    return rating_models[parameter]

# -------- PREDICT RATING FOR ONE PARAMETER --------
def predict_rating_for_parameter(parameter, image_np):
    try:
        rating_model = get_rating_model(parameter)

        if rating_model is None:
            return None, None

        rating_result = rating_model.predict(
            source=image_np,
            verbose=False,
            save=False,
            save_txt=False,
            save_crop=False
        )

        if not rating_result:
            print(f"Rating prediction returned no results for: {parameter}")
            return None, None

        result = rating_result[0]

        if result.probs is None:
            print(
                f"Rating model is not a classification model, "
                f"or it returned no class probabilities for: {parameter}"
            )
            return None, None

        rating_probs = result.probs
        rating_class_id = int(rating_probs.top1)

        model_names = result.names
        rating = (
            model_names[rating_class_id]
            if isinstance(model_names, dict)
            else model_names[rating_class_id]
        )

        rating_confidence = float(rating_probs.top1conf)

        return rating, rating_confidence

    except Exception as error:
        print(f"Rating prediction failed for '{parameter}': {error}")
        return None, None

# -------- SEGMENTATION PREDICTION --------
def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(
        source=image_np,
        conf=conf,
        imgsz=imgsz,
        verbose=False,
        save=False,
        save_txt=False,
        save_crop=False
    )

    if not results:
        return []

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = segmentation_model.names
    predictions = []

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = (
            names[class_id]
            if isinstance(names, dict)
            else names[class_id]
        )

        predictions.append((class_name, confidence))

    return sorted(predictions, key=lambda item: item[1], reverse=True)

# -------- MAP DETECTED OBJECTS TO PARAMETERS --------
def filter_candidates(candidates, section=None, category=None, domain=None):
    section_norm = normalize_text(section)
    category_norm = normalize_text(category)
    domain_norm = normalize_text(domain)

    filtered = candidates

    if section_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["section"]) == section_norm
        ]

    if category_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["category"]) == category_norm
        ]

    if domain_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["domain"]) == domain_norm
        ]

    return filtered


def map_to_parameters(
    object_preds,
    section=None,
    category=None,
    domain=None,
    topk=3
):
    if not object_preds:
        return []

    candidates = []

    for object_name, object_confidence in object_preds:
        parameter_mappings = OBJECT_TO_PARAMETERS.get(object_name, [])

        for parameter, parameter_section, parameter_category, parameter_domain, prior in parameter_mappings:
            candidates.append({
                "parameter": parameter,
                "section": parameter_section,
                "category": parameter_category,
                "domain": parameter_domain,
                "score": float(object_confidence) * float(prior),
            })

    if not candidates:
        return []

    # Preserve all raw candidates for fallback.
    all_candidates = candidates

    # Most precise: Section + Category + Domain.
    filtered = filter_candidates(
        all_candidates,
        section=section,
        category=category,
        domain=domain
    )

    if filtered:
        candidates = filtered
    else:
        # Next: Category + Domain.
        filtered = filter_candidates(
            all_candidates,
            category=category,
            domain=domain
        )

        if filtered:
            candidates = filtered
        else:
            # Next: Domain only.
            filtered = filter_candidates(
                all_candidates,
                domain=domain
            )

            if filtered:
                candidates = filtered
            else:
                # Final fallback: use segmentation candidates without hierarchy filtering.
                candidates = all_candidates

    best_by_parameter = {}

    for candidate in candidates:
        parameter = candidate["parameter"]

        if (
            parameter not in best_by_parameter
            or candidate["score"] > best_by_parameter[parameter]["score"]
        ):
            best_by_parameter[parameter] = candidate

    ranked_parameters = list(best_by_parameter.values())
    ranked_parameters.sort(key=lambda item: item["score"], reverse=True)

    return ranked_parameters[:topk]

# -------- NORMAL AI PREDICTION --------
def predict_image(image_np, section, category, domain, received_parameter):
    object_predictions = run_segmentation(image_np)

    parameter_predictions = map_to_parameters(
        object_predictions,
        section=section,
        category=category,
        domain=domain,
        topk=3
    )

    detected_objects_top3 = [
        object_name
        for object_name, _ in object_predictions[:3]
    ]

    predicted_parameters_top3 = []

    for parameter_item in parameter_predictions:
        parameter_name = parameter_item["parameter"]
        parameter_confidence = float(parameter_item["score"])

        rating, rating_confidence = predict_rating_for_parameter(
            parameter_name,
            image_np
        )

        predicted_parameters_top3.append({
            "parameter": parameter_name,
            "confidence": round(parameter_confidence, 4),
            "rating": rating,
            "rating_type": get_rating_type(parameter_name, rating),
            "rating_confidence": (
                round(rating_confidence, 4)
                if rating_confidence is not None
                else None
            )
        })

    if predicted_parameters_top3:
        top_prediction = predicted_parameters_top3[0]

        predicted_parameter = top_prediction["parameter"]
        parameter_confidence = top_prediction["confidence"]
        predicted_rating = top_prediction["rating"]
        predicted_rating_type = top_prediction["rating_type"]
        rating_confidence = top_prediction["rating_confidence"]
    else:
        predicted_parameter = None
        parameter_confidence = None
        predicted_rating = None
        predicted_rating_type = None
        rating_confidence = None

    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": received_parameter,
        "prediction_applicable": True,
        "message": "Prediction completed.",
        "predicted_parameter": predicted_parameter,
        "parameter_confidence": parameter_confidence,
        "detected_objects_top3": detected_objects_top3,
        "predicted_parameters_top3": predicted_parameters_top3,
        "predicted_rating": predicted_rating,
        "predicted_rating_type": predicted_rating_type,
        "rating_confidence": rating_confidence
    }

# -------- NOT-APPLICABLE RESPONSE --------
def not_applicable_response(
    section,
    category,
    domain,
    received_parameter
):
    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": received_parameter,
        "prediction_applicable": False,
        "message": "Not applicable for prediction.",
        "predicted_parameter": "Not applicable for prediction",
        "parameter_confidence": None,
        "detected_objects_top3": [],
        "predicted_parameters_top3": [],
        "predicted_rating": None,
        "predicted_rating_type": None,
        "rating_confidence": None
    }

# -------- API ENDPOINT --------
async def handle_predict(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    parameter: str = Form(None)
):
    """
    Multipart form-data fields expected from mobile:

    file      : uploaded image file (required)
    section   : selected section name (optional)
    category  : selected category name (optional)
    domain    : selected domain name (optional)
    parameter : selected Checklist_Name / parameter (optional)
    """

    prediction_applicable = get_parameter_prediction_applicability(parameter)

    if prediction_applicable is False:
        return not_applicable_response(
            section=section,
            category=category,
            domain=domain,
            received_parameter=parameter
        )

    contents = await file.read()

    image = Image.open(io.BytesIO(contents))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image_np = np.array(image)

    return predict_image(
        image_np=image_np,
        section=section,
        category=category,
        domain=domain,
        received_parameter=parameter
    )

# Replacement block for main.py, from fetch_top_atr_recommendations
# up to (but not including) @app.post("/predict").
# Uses the existing main.py imports, SQL_CONN_STR and handle_predict.


def load_atr_filter_options():
    csv_path = os.getenv(
        "ATR_CSV_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "ATR_csv.csv"),
    )
    columns = {
        "parameters": "ParameterName",
        "jscs": "JSCName",
        "zones": "Zone",
    }

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(csv_path, newline="", encoding=encoding) as csv_file:
                reader = csv.DictReader(csv_file)
                if not reader.fieldnames:
                    raise ValueError("ATR_csv.csv is empty or has no header row.")
                headers = {
                    header.strip().casefold(): header
                    for header in reader.fieldnames
                    if header
                }
                missing = [
                    column for column in columns.values()
                    if column.casefold() not in headers
                ]
                if missing:
                    raise ValueError(
                        f"ATR_csv.csv is missing columns: {', '.join(missing)}"
                    )

                values = {key: {} for key in columns}
                for row in reader:
                    for key, column in columns.items():
                        value = str(row.get(headers[column.casefold()]) or "").strip()
                        if value and value.casefold() != "null":
                            values[key].setdefault(value.casefold(), value)
                return {
                    key: sorted(items.values(), key=str.casefold)
                    for key, items in values.items()
                }
        except UnicodeDecodeError:
            continue

    raise ValueError("Could not decode ATR_csv.csv as UTF-8 or Windows-1252.")


@app.get("/recommendations/filters")
def atr_filter_options():
    try:
        return load_atr_filter_options()
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load filter options from ATR_csv.csv: {error}",
        ) from error


def fetch_top_atr_recommendations(
    parameter_name,
    jsc_name,
    zone_name,
):
    """Return up to three ATR photos whose ranking is explicitly Positive."""
    manifest_path = os.getenv(
        "ATR_CSV_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "ATR_csv.csv"),
    )
    predictions_path = os.getenv(
        "ATR_RANKING_PREDICTIONS_CSV",
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "JSCPictures",
            "sorted_by_jsc",
            "yolo_predictions",
            "all_parameter_ranking_predictions.csv",
        ),
    )
    try:
        manifest_rows = _read_csv_rows(manifest_path)
        prediction_rows = _read_csv_rows(predictions_path)
    except (OSError, UnicodeError, ValueError) as error:
        raise RuntimeError(
            f"Could not load ATR manifest or ranking predictions: {error}"
        ) from error

    required_manifest_columns = {
        "ParameterName", "JSCName", "Zone", "DomainName",
        "AuditMonth", "AuditCycle", "atr_photo1", "atr_photo2", "atr_photo3",
    }
    required_prediction_columns = {
        "JSC", "Parameter", "FileName", "PredictedRanking", "Confidence",
    }
    if not manifest_rows or not required_manifest_columns.issubset(manifest_rows[0]):
        raise RuntimeError("ATR_csv.csv is missing required ATR photo or filter columns.")
    if not prediction_rows or not required_prediction_columns.issubset(prediction_rows[0]):
        raise RuntimeError(
            "ATR ranking predictions CSV is missing required rating columns."
        )

    wanted_parameter = key_of(parameter_name)
    wanted_jsc = key_of(jsc_name)
    wanted_zone = key_of(zone_name)
    positive_predictions = {}
    for prediction in prediction_rows:
        filename = unquote(urlsplit(
            str(prediction.get("FileName") or "").strip()
        ).path).rsplit("/", 1)[-1].casefold()
        if not filename:
            continue
        if (
            key_of(prediction.get("JSC")) != wanted_jsc
            or key_of(prediction.get("Parameter")) != wanted_parameter
        ):
            continue
        predicted_rating = prediction.get("PredictedRanking")
        if get_rating_type(parameter_name, predicted_rating) != "Positive":
            continue
        try:
            confidence = float(prediction.get("Confidence") or 0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence > positive_predictions.get(filename, {}).get("confidence", -1):
            positive_predictions[filename] = {
                "rating": str(predicted_rating or "").strip(),
                "confidence": confidence,
            }

    recommendations = []
    seen = set()
    for row in manifest_rows:
        if (
            key_of(row.get("ParameterName")) != wanted_parameter
            or key_of(row.get("JSCName")) != wanted_jsc
            or key_of(row.get("Zone")) != wanted_zone
        ):
            continue

        for photo_index in range(1, 4):
            blob_url = str(row.get(f"atr_photo{photo_index}") or "").strip()
            if not blob_url or blob_url.casefold() == "null":
                continue
            filename = unquote(urlsplit(blob_url).path).rsplit("/", 1)[-1].casefold()
            prediction = positive_predictions.get(filename)
            if not prediction or filename in seen:
                continue
            seen.add(filename)
            recommendations.append({
                "BlobURL": blob_url,
                "ParameterName": row.get("ParameterName", ""),
                "DomainName": row.get("DomainName", ""),
                "JSCName": row.get("JSCName", ""),
                "ZoneName": row.get("Zone", ""),
                "AuditMonth": row.get("AuditMonth", ""),
                "AuditCycle": row.get("AuditCycle", ""),
                "PredictedRating": prediction["rating"],
                "PredictedRatingType": "Positive",
                "Confidence": prediction["confidence"],
            })

    recommendations.sort(key=lambda item: item["Confidence"], reverse=True)
    return recommendations[:3]


def _read_csv_rows(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, newline="", encoding=encoding) as csv_file:
                return list(csv.DictReader(csv_file))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode CSV file: {path}")

@app.post('/recommendations/top-3')
async def recommend_top_three_atr_photos(
    jsc: str = Form(...),
    parameter: str = Form(...),
    zone: str = Form(...),
):
    """Return matching ATR photos using the supplied JSC, parameter, and zone."""
    parameter = parameter.strip()
    jsc = jsc.strip()
    zone = zone.strip()
    if not parameter or not jsc or not zone:
        raise HTTPException(
            status_code=422,
            detail="JSC, parameter, and zone are required.",
        )

    try:
        response = {
            'jsc_filter': jsc,
            'parameter_filter': parameter,
            'zone_filter': zone,
            'positive_only': True,
            'recommendation_count': 0,
            'recommendations': [],
        }

        recommendations = await asyncio.to_thread(
            fetch_top_atr_recommendations,
            parameter_name=parameter,
            jsc_name=jsc,
            zone_name=zone,
        )
        response['recommendation_count'] = len(recommendations)
        response['recommendations'] = recommendations
        response['message'] = (
            'Positive ATR recommendations retrieved.' if recommendations
            else 'No positive ATR photos found for these filters.'
        )
        return response

    except HTTPException:
        raise
    except RuntimeError as error:
        traceback.print_exc()
        return JSONResponse(status_code=503, content={'detail': str(error)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(
            status_code=503,
            content={'detail': 'Could not generate ATR recommendations.'},
        )

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    parameter: str = Form(None)
):
    # Unhandled errors would reach the browser without CORS headers and look like
    # a network failure. Catching them here returns a readable JSON error instead,
    # and prints the full traceback in this console window.
    try:
        return await handle_predict(file, section, category, domain, parameter)
    except Exception as error:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(error).__name__}: {error}"}
        )

# -------- HEALTH CHECK --------
@app.get("/")
def home():
    return {
        "message": "YOLO Prediction API is running",
        "running_file": os.path.abspath(__file__),
        "features": ["positive_negative", "cors", "json_errors"]
    }
