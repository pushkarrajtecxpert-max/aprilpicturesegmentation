"""
batch_predict.py

Runs your existing TPM inspection pipeline (segmentation -> object->parameter
mapping -> rating classification) over a batch of already-captured audit
images, instead of one image per HTTP request like the FastAPI service does.

For each record it:
  1. Downloads the image from ImageUrl.
  2. Runs the same predict_image() logic as your /predict endpoint, passing
     Domain and ParameterName through exactly like the mobile app would.
  3. Compares the predicted rating against the ground-truth RatingName.
  4. Writes a row-by-row CSV of results plus an accuracy summary at the end.

Run it on the same Windows machine that hosts the models (paths below match
your FastAPI file), since the segmentation model and all per-parameter rating
models are loaded from local disk exactly as in production.

Usage
-----
    python batch_predict.py --input records.csv --output results.csv

records.csv must have these columns (same as your audit export):
    FileCode, GroupName, ParameterName, RatingName, ImageUrl, Domain

If you omit --input, the 43 rows you pasted are used directly (see
SAMPLE_RECORDS below), so you can smoke-test the loop with no CSV file.

Note: the DB "IsPredictionApplicable" check from the FastAPI service is
deliberately left out here — this script is for scoring a fixed batch of
records you already chose, not for deciding whether to run AI at all.
If you need that check too, import get_parameter_prediction_applicability
from your service module and call it before predict_image() below.
"""

import argparse
import csv
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
from ultralytics import YOLO

# ----------------------------------------------------------------------------
# CONFIG — identical to the FastAPI service so this scores images exactly the
# way production does.
# ----------------------------------------------------------------------------
BASE_PATH = "D:/top_accuracy_training/runs/classify"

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
    "Water Tank Connection": [
        ("Water Tank Connection", "Water Supply & Arrangements", 1.0)
    ],
    "Wiper": [("Wiper", "Material", 1.0)],
}

# ----------------------------------------------------------------------------
# SAMPLE DATA — the rows you pasted, used only when --input is not given.
# ----------------------------------------------------------------------------
SAMPLE_RECORDS = [
    {"FileCode": "ADCF000774808", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/de0a20e4-37c1-4037-92bb-a23cb62ba8bb.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000775027", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/bcfc324f-92b4-4203-9d6a-b0d4f70b0145.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000780233", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/5c752831-5c32-4e99-81af-3d8147210f04.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000768737", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/41112c52-6ab1-418d-a0ca-f474fe9b3558.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000783833", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/62e63f7d-d8ae-482d-8d60-00970f55d398.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000773710", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/d4f6847c-c239-4fc5-a3b7-a988e00bb910.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000769543", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/f897e14f-847c-41af-a772-cd0e30ea59b1.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000776443", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/13baad99-b33a-4ee9-b458-e0cb750e62f0.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000775427", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/0f90c039-c867-4c68-8e6b-2781cdf52db8.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000769038", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/c2be8b86-99f7-4ed5-903d-dc5b085f21fe.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000784305", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/df425044-2dc2-443d-9474-544a985a28a2.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000782706", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/d216815f-e868-48dd-8230-26532a2e2a02.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000785660", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/df0e155c-488a-4c59-8909-c763593b9514.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000783616", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/7ca71e53-966e-4174-ac58-ff126bde4792.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000770568", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/92023bf4-623c-472d-98e6-a507c4d6ca05.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000782577", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/7c21d1aa-80b1-47f2-a8bc-fe93ca3162b5.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000787150", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/78a3aaf8-d867-4187-aeb4-54a19a6e5201.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000782344", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/14474d08-61b7-48c3-98d0-ed7f24588dac.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000783482", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/fe275192-4d62-4ca6-bc73-b1f903e975a3.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000784209", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/945e985f-a60a-4cad-a220-d4a2c4244413.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000773135", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/2f1ad247-74cb-43d6-84fd-74c800839a17.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000781883", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/98dde929-5eca-4c32-83f4-3b040da539b7.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000787004", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/00809ead-bbd6-4b31-bbd2-3048211e41d4.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000777835", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/f647d57c-560e-4bcb-8de0-6ee03c4388b3.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000777240", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/790d30cb-c4c5-460d-8bfb-86b75abcbf5e.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000782884", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/35cb0dd2-747b-40e7-aa6f-354bf150e060.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000785401", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/ec9f6623-bc5a-476e-85a7-d10d4fdd02b2.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000771262", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/1ac900be-5bfd-46d7-9e1d-68fcca891a41.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000788176", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/edfe59a9-2714-4598-af02-db4d8ac514c4.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000776037", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/1a679b04-ad75-4510-8e9a-567fa47627e3.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000772601", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Damaged", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/98ece3b0-cc6a-441a-9901-95b92ee706ae.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000783403", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/028de522-8e37-4586-9d3f-9712c5b30a5a.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000789293", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/243ef253-e5b4-4872-8827-c28c1e831bb7.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000781487", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/25bba470-a91f-41dd-a661-f70a9eefefca.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000789205", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/56395cac-e993-437b-87a7-9a166cf1fb23.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000780559", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/1bd49b9f-b48c-4885-9ea4-7e67998f0b73.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000777287", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/1ff17a58-eb06-4993-bcdf-de581a076eef.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000772078", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/deaece2b-fbe9-4b1a-8bdd-58905ad15e06.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000787349", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/c628a76c-26d4-4290-9309-f8ec2f6c10b7.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000773046", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/38d0861d-84fd-4443-8e1f-cf91cc7de6cf.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000767732", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/d2efd1ec-ac06-4bc9-97bf-2956704889cc.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000789379", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/9b4df273-14fa-47b5-a59d-66795352b01d.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000777608", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/f0aef1c4-9976-4005-8f5b-d5dbf46cc79d.jpg", "Domain": "Cleanliness & Hygiene"},
    {"FileCode": "ADCF000781861", "GroupName": "Cleaning", "ParameterName": "Bin", "RatingName": "Missing", "ImageUrl": "https://tecxpertstorageci1.blob.core.windows.net/audit-production/Sep-2026-Cycle 1/14cf9f33-4ac5-4781-89f3-8d98490d2fa5.jpg", "Domain": "Cleanliness & Hygiene"},
]

# ----------------------------------------------------------------------------
# TEXT NORMALIZATION
# ----------------------------------------------------------------------------
def normalize_text(value):
    if value is None:
        return ""
    value = str(value).strip().lower()
    value = value.replace("&", "and")
    value = value.replace("–", "-").replace("—", "-")
    return " ".join(value.split())


# ----------------------------------------------------------------------------
# MODEL LOADING — segmentation model loaded once at import time; rating
# models are lazy-loaded and cached, same as the API.
# ----------------------------------------------------------------------------
print("Loading segmentation model...")
segmentation_model = YOLO(f"{BASE_PATH}/all_parameter_new/weights/seg-best.pt")
rating_models = {}


def get_rating_model(parameter):
    if not parameter:
        return None

    folder_name = PARAMETER_TO_FOLDER.get(parameter)
    if not folder_name:
        print(f"Rating folder mapping not found for parameter: {parameter}")
        return None

    model_path = f"{BASE_PATH}/{folder_name}/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Rating model not found for parameter: {parameter}. Expected path: {model_path}")
        return None

    if parameter not in rating_models:
        try:
            rating_models[parameter] = YOLO(model_path)
            print(f"Loaded rating model for: {parameter}")
        except Exception as error:
            print(f"Could not load rating model for '{parameter}' from '{model_path}': {error}")
            return None

    return rating_models[parameter]


def predict_rating_for_parameter(parameter, image_np):
    try:
        rating_model = get_rating_model(parameter)
        if rating_model is None:
            return None, None

        rating_result = rating_model.predict(
            source=image_np, verbose=False, save=False, save_txt=False, save_crop=False
        )
        if not rating_result:
            print(f"Rating prediction returned no results for: {parameter}")
            return None, None

        result = rating_result[0]
        if result.probs is None:
            print(f"Rating model returned no class probabilities for: {parameter}")
            return None, None

        rating_probs = result.probs
        rating_class_id = int(rating_probs.top1)
        model_names = result.names
        rating = model_names[rating_class_id]
        rating_confidence = float(rating_probs.top1conf)
        return rating, rating_confidence

    except Exception as error:
        print(f"Rating prediction failed for '{parameter}': {error}")
        return None, None


def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(
        source=image_np, conf=conf, imgsz=imgsz, verbose=False, save=False, save_txt=False, save_crop=False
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
        class_name = names[class_id]
        predictions.append((class_name, confidence))

    return sorted(predictions, key=lambda item: item[1], reverse=True)


def map_to_parameters(object_preds, domain=None, topk=3):
    if not object_preds:
        return []

    normalized_domain = normalize_text(domain) if domain else ""
    candidates = []
    for object_name, object_confidence in object_preds:
        for parameter, parameter_domain, prior in OBJECT_TO_PARAMETERS.get(object_name, []):
            candidates.append({
                "parameter": parameter,
                "domain": parameter_domain,
                "score": float(object_confidence) * float(prior),
            })

    if not candidates:
        return []

    if normalized_domain:
        domain_candidates = [c for c in candidates if normalize_text(c["domain"]) == normalized_domain]
        if domain_candidates:
            candidates = domain_candidates

    best_by_parameter = {}
    for candidate in candidates:
        parameter = candidate["parameter"]
        if parameter not in best_by_parameter or candidate["score"] > best_by_parameter[parameter]["score"]:
            best_by_parameter[parameter] = candidate

    ranked = list(best_by_parameter.values())
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:topk]


def predict_image(image_np, domain, received_parameter):
    object_predictions = run_segmentation(image_np)
    parameter_predictions = map_to_parameters(object_predictions, domain=domain, topk=3)
    detected_objects_top3 = [name for name, _ in object_predictions[:3]]

    predicted_parameters_top3 = []
    for parameter_item in parameter_predictions:
        parameter_name = parameter_item["parameter"]
        parameter_confidence = float(parameter_item["score"])
        rating, rating_confidence = predict_rating_for_parameter(parameter_name, image_np)
        predicted_parameters_top3.append({
            "parameter": parameter_name,
            "confidence": round(parameter_confidence, 4),
            "rating": rating,
            "rating_confidence": round(rating_confidence, 4) if rating_confidence is not None else None,
        })

    if predicted_parameters_top3:
        top = predicted_parameters_top3[0]
        predicted_parameter = top["parameter"]
        parameter_confidence = top["confidence"]
        predicted_rating = top["rating"]
        rating_confidence = top["rating_confidence"]
    else:
        predicted_parameter = None
        parameter_confidence = None
        predicted_rating = None
        rating_confidence = None

    return {
        "received_domain": domain,
        "received_parameter": received_parameter,
        "predicted_parameter": predicted_parameter,
        "parameter_confidence": parameter_confidence,
        "detected_objects_top3": detected_objects_top3,
        "predicted_parameters_top3": predicted_parameters_top3,
        "predicted_rating": predicted_rating,
        "rating_confidence": rating_confidence,
    }


# ----------------------------------------------------------------------------
# IMAGE LOADING — local folder first, URL download as fallback
# ----------------------------------------------------------------------------
from urllib.parse import unquote, urlparse


def url_to_filename(url):
    """Extracts the plain filename (e.g. de0a20e4-...jpg) from a blob URL."""
    path = urlparse(url).path
    return unquote(os.path.basename(path))


def load_image_array(image_path_or_bytes):
    """Shared decode step: EXIF-transpose, convert to RGB numpy array."""
    image = Image.open(image_path_or_bytes)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    return np.array(image)


def load_local_image(image_dir, url):
    """Looks for <image_dir>/<filename from url>. Returns None if not found."""
    filename = url_to_filename(url)
    candidate = Path(image_dir) / filename
    if candidate.exists():
        return load_image_array(candidate)
    return None


def download_image(url, retries=3, timeout=20):
    """Downloads an image URL and returns an RGB numpy array, EXIF-corrected."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return load_image_array(io.BytesIO(response.content))
        except Exception as error:
            last_error = error
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download image after {retries} attempts: {last_error}")


def get_image(url, image_dir=None):
    """Reads from image_dir if given and the file is found there; else downloads."""
    if image_dir:
        local = load_local_image(image_dir, url)
        if local is not None:
            return local
        raise RuntimeError(
            f"Image not found locally: {url_to_filename(url)} (looked in {image_dir})"
        )
    return download_image(url)


# ----------------------------------------------------------------------------
# BATCH LOOP
# ----------------------------------------------------------------------------
def load_records(input_path):
    if input_path is None:
        print(f"No --input given, using {len(SAMPLE_RECORDS)} embedded sample records.")
        return SAMPLE_RECORDS

    suffix = Path(input_path).suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(input_path)
        records = df.to_dict(orient="records")
    else:
        records = None
        last_error = None
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                with open(input_path, newline="", encoding=encoding) as f:
                    reader = csv.DictReader(f)
                    records = list(reader)
                break
            except UnicodeDecodeError as error:
                last_error = error
        if records is None:
            raise RuntimeError(f"Could not decode {input_path} as utf-8-sig, cp1252, or latin-1: {last_error}")

    print(f"Loaded {len(records)} records from {input_path}")
    return records


def run_batch(records, output_path, image_dir=None):
    fieldnames = [
        "FileCode", "GroupName", "Domain", "ActualParameter", "ActualRating",
        "PredictedParameter", "ParameterConfidence",
        "PredictedRating", "RatingConfidence",
        "ParameterMatch", "RatingMatch", "DetectedObjectsTop3", "Error",
    ]

    total = len(records)
    parameter_matches = 0
    rating_matches = 0
    scored = 0
    rows = []

    write_xlsx = Path(output_path).suffix.lower() in (".xlsx", ".xlsm")
    csv_f = None
    writer = None
    if not write_xlsx:
        csv_f = open(output_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()

    try:
        for i, record in enumerate(records, start=1):
            file_code = record["FileCode"]
            domain = record.get("Domain")
            actual_parameter = record.get("ParameterName")
            actual_rating = record.get("RatingName")
            image_url = record["ImageUrl"]

            print(f"[{i}/{total}] {file_code} ...", end=" ", flush=True)

            row = {
                "FileCode": file_code,
                "GroupName": record.get("GroupName"),
                "Domain": domain,
                "ActualParameter": actual_parameter,
                "ActualRating": actual_rating,
                "PredictedParameter": None,
                "ParameterConfidence": None,
                "PredictedRating": None,
                "RatingConfidence": None,
                "ParameterMatch": None,
                "RatingMatch": None,
                "DetectedObjectsTop3": None,
                "Error": None,
            }

            try:
                image_np = get_image(image_url, image_dir=image_dir)
                result = predict_image(image_np, domain=domain, received_parameter=actual_parameter)

                row["PredictedParameter"] = result["predicted_parameter"]
                row["ParameterConfidence"] = result["parameter_confidence"]
                row["PredictedRating"] = result["predicted_rating"]
                row["RatingConfidence"] = result["rating_confidence"]
                row["DetectedObjectsTop3"] = ";".join(result["detected_objects_top3"])

                parameter_match = (
                    normalize_text(result["predicted_parameter"]) == normalize_text(actual_parameter)
                )
                rating_match = (
                    normalize_text(result["predicted_rating"]) == normalize_text(actual_rating)
                )
                row["ParameterMatch"] = parameter_match
                row["RatingMatch"] = rating_match

                scored += 1
                parameter_matches += int(parameter_match)
                rating_matches += int(rating_match)

                print(f"predicted parameter={result['predicted_parameter']!r} rating={result['predicted_rating']!r}")

            except Exception as error:
                row["Error"] = str(error)
                print(f"FAILED: {error}")

            rows.append(row)
            if writer is not None:
                writer.writerow(row)
                csv_f.flush()
    finally:
        if csv_f is not None:
            csv_f.close()

    if write_xlsx:
        pd.DataFrame(rows, columns=fieldnames).to_excel(output_path, index=False)

    print("\n----- Summary -----")
    print(f"Total records:        {total}")
    print(f"Successfully scored:  {scored}")
    print(f"Failed (download/etc): {total - scored}")
    if scored:
        print(f"Parameter match rate: {parameter_matches / scored:.1%} ({parameter_matches}/{scored})")
        print(f"Rating match rate:    {rating_matches / scored:.1%} ({rating_matches}/{scored})")
    print(f"Results written to:  {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Batch-score audit images against the TPM prediction pipeline.")
    parser.add_argument("--input", "-i", default=r"D:\SeptemberPictures\dataset_export (1)_csv.csv", help="CSV or XLSX file with FileCode,GroupName,ParameterName,RatingName,ImageUrl,Domain columns.")
    parser.add_argument("--output", "-o", default="batch_predict_results.xlsx", help="Path to write results to (.csv or .xlsx, inferred from the extension).")
    parser.add_argument(
        "--image-dir", "-d",
        default=r"D:\SeptemberPictures\dataset_export (1)",
        help="Local folder containing the already-downloaded images, matched by filename from each ImageUrl. "
             "Pass --image-dir '' to force downloading from ImageUrl instead.",
    )
    args = parser.parse_args()

    records = load_records(args.input)
    run_batch(records, args.output, image_dir=(args.image_dir or None))


if __name__ == "__main__":
    main()