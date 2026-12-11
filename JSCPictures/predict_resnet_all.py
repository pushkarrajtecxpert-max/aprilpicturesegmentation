import os
import torch
import pandas as pd

from PIL import Image
from torchvision import models, transforms
from torch import nn


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ROOT = r"D:\Sachin\Sep-2026_Resnet"

IMAGE_DIR = r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures\sorted_by_jsc"

OUTPUT_ROOT = r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures\sorted_by_jsc\resnet_predictions"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Save the master CSV every N images so a crash does not lose everything
CHECKPOINT_EVERY = 500

os.makedirs(OUTPUT_ROOT, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("============================================")
print("RESNET MULTI-MODEL PREDICTION")
print("============================================")
print("Device:", device)
print("Model Root:", MODEL_ROOT)
print("Image Directory:", IMAGE_DIR)
print("Output Directory:", OUTPUT_ROOT)
print("============================================")


# ============================================================
# FIND ALL RESNET MODELS
# ============================================================

model_files = []

for root, dirs, files in os.walk(MODEL_ROOT):
    for filename in files:
        if filename.lower() == "resnet50_best.pth":
            model_files.append(os.path.join(root, filename))

print("\nModels found:", len(model_files))
for model_path in model_files:
    print("MODEL:", model_path)


# ============================================================
# FIND ALL IMAGES (RECURSIVE - images live inside JSC subfolders)
# ============================================================

output_root_abs = os.path.abspath(OUTPUT_ROOT)

image_paths = []

for root, dirs, files in os.walk(IMAGE_DIR):

    # Do not scan the prediction output folder
    dirs[:] = [
        d for d in dirs
        if os.path.abspath(os.path.join(root, d)) != output_root_abs
    ]

    for filename in files:
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            image_paths.append(os.path.join(root, filename))

image_paths.sort()

print("\nImages found:", len(image_paths))

if not image_paths:
    raise SystemExit("No images found. Check IMAGE_DIR.")


# ============================================================
# LOAD ALL MODELS
# ============================================================

loaded_models = []

for model_path in model_files:

    try:
        print("\n--------------------------------------------")
        print("Loading:", model_path)

        checkpoint = torch.load(model_path, map_location=device)

        class_names = checkpoint["class_names"]
        num_classes = checkpoint["num_classes"]
        image_size = checkpoint["image_size"]

        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()

        parameter_name = os.path.basename(os.path.dirname(model_path))

        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        loaded_models.append({
            "parameter": parameter_name,
            "model_path": model_path,
            "model": model,
            "class_names": class_names,
            "transform": transform
        })

        print("Parameter:", parameter_name)
        print("Classes:", class_names)
        print("Model loaded successfully.")

    except Exception as e:
        print("ERROR loading model:", model_path)
        print(e)

print("\n============================================")
print("Successfully loaded models:", len(loaded_models))
print("============================================")

if not loaded_models:
    raise SystemExit("No models loaded. Check MODEL_ROOT.")


# ============================================================
# PREDICTION
# ============================================================

MASTER_CSV = os.path.join(OUTPUT_ROOT, "all_resnet_predictions.csv")

results = []

for image_index, image_path in enumerate(image_paths, start=1):

    relative_path = os.path.relpath(image_path, IMAGE_DIR)
    parts = relative_path.split(os.sep)

    # First folder under IMAGE_DIR is the JSC name
    jsc_name = parts[0] if len(parts) > 1 else ""
    filename = parts[-1]

    print(f"\n[{image_index}/{len(image_paths)}] {relative_path}")

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as image_error:
        print("ERROR IMAGE:", relative_path)
        print(image_error)
        continue

    for model_info in loaded_models:

        parameter = model_info["parameter"]
        model = model_info["model"]
        class_names = model_info["class_names"]
        transform = model_info["transform"]

        try:
            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.inference_mode():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, dim=1)

            predicted_class = class_names[predicted.item()]
            confidence_value = confidence.item() * 100

            results.append({
                "JSC": jsc_name,
                "FileName": filename,
                "RelativePath": relative_path,
                "Parameter": parameter,
                "PredictedClass": predicted_class,
                "Confidence": round(confidence_value, 2)
            })

            print(f"  {parameter} -> {predicted_class} ({confidence_value:.2f}%)")

        except Exception as model_error:
            print(f"  ERROR: {parameter}")
            print(model_error)

    if image_index % CHECKPOINT_EVERY == 0:
        pd.DataFrame(results).to_csv(MASTER_CSV, index=False)
        print(f"  [checkpoint saved: {len(results)} predictions]")


# ============================================================
# SAVE MASTER CSV
# ============================================================

df = pd.DataFrame(results)
df.to_csv(MASTER_CSV, index=False)


# ============================================================
# SAVE ONE CSV PER MODEL/PARAMETER
# ============================================================

if not df.empty:

    for parameter, parameter_df in df.groupby("Parameter"):

        parameter_output_dir = os.path.join(OUTPUT_ROOT, parameter)
        os.makedirs(parameter_output_dir, exist_ok=True)

        parameter_csv = os.path.join(parameter_output_dir, "predictions.csv")
        parameter_df.to_csv(parameter_csv, index=False)
        print("Saved:", parameter_csv)

    # One row per image, one column per parameter (class + confidence)
    wide = df.pivot_table(
        index=["JSC", "FileName", "RelativePath"],
        columns="Parameter",
        values=["PredictedClass", "Confidence"],
        aggfunc="first"
    )
    wide.columns = [f"{param}_{metric}" for metric, param in wide.columns]
    wide = wide.reset_index()

    WIDE_CSV = os.path.join(OUTPUT_ROOT, "all_resnet_predictions_wide.csv")
    wide.to_csv(WIDE_CSV, index=False)
    print("Saved:", WIDE_CSV)


# ============================================================
# COMPLETE
# ============================================================

print("\n============================================")
print("PREDICTION COMPLETE")
print("============================================")
print("Models:", len(loaded_models))
print("Images:", len(image_paths))
print("Predictions:", len(results))
print("Master CSV:", MASTER_CSV)
print("============================================")