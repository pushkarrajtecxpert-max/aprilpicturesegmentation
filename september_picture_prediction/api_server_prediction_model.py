from fastapi import FastAPI, UploadFile, File, Form
from ultralytics import YOLO
from PIL import Image, ImageOps
import numpy as np
import io
import os
import pyodbc
from fastapi.responses import HTMLResponse
from pathlib import Path




app = FastAPI()


# -------- BASE PATH --------
BASE_PATH = "D:\\Sachin\\August-2026_Segmentation"





# -------- SQL SERVER CONNECTION --------
# Recommended production approach:
# Create a Windows environment variable named TPM_SQL_CONN_STR,
# then restart the Windows service.
DEFAULT_SQL_CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=tecxpertsqldb-ci-b.database.windows.net;"
    "DATABASE=TPM;"
    "UID=tpm_client;"
    "PWD=Tecxpert@123.!;"
    "Encrypt=yes;"
    "TrustServerCertificate=no;"
    "Connection Timeout=10;"
)

SQL_CONN_STR = os.getenv("TPM_SQL_CONN_STR", DEFAULT_SQL_CONN_STR)

# -------- LOAD SEGMENTATION MODEL --------
segmentation_model = YOLO(
    f"{BASE_PATH}/segv4.pt"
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
    value = value.replace("–", "-").replace("—", "-")

    return " ".join(value.split())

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
        rating_confidence = top_prediction["rating_confidence"]
    else:
        predicted_parameter = None
        parameter_confidence = None
        predicted_rating = None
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
        "rating_confidence": None
    }

# -------- API ENDPOINT --------
@app.post("/predict")
async def predict(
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

# -------- HEALTH CHECK --------
BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
async def home():

    return HTML_FILE.read_text(encoding="utf-8")