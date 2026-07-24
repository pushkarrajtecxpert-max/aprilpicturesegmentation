"""
Run YOLO segmentation models across ALL trained categories, matching each
category to an input subfolder of the same name.

Expected input layout:
    INPUT_DIR/
        Bin/                <- images for the "Bin" category
        Bleaching Powder/
        Bolting/
        ...

For each category found on disk with BOTH a trained model AND a matching
input subfolder, this runs process_image (mask / contour / isolated crop /
LabelMe JSON) on every image in that subfolder, writing results to:
    OUTPUT_DIR/<category>/<image_basename>/

Categories with no matching input subfolder are skipped (not an error).
Categories with no trained model on disk are skipped with a warning.

Usage:
    python batch_segment_crop_all_categories.py
(edit BASE_MODEL_PATH / INPUT_DIR / OUTPUT_DIR below, or pass as args)
"""

import os
import json
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

LABELME_VERSION = "6.3.1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_MODEL_PATH = r"D:\top_accuracy_training_segmentation\runs\segment"

# Category name (used for input subfolder + output subfolder)
#   -> folder name on disk under BASE_MODEL_PATH
# Updated from `dir` listing dated 20-07-2026.
SEGMENTATION_MODEL_FOLDER = {
    "Bin":                      "Bin",
    "Bleaching Powder":         "Bleaching Powder",
    "Bolting":                  "Bolting",
    "Broom":                    "Broom",
    "Door (Cleaning)":          "Door (Cleaning)1",
    "Drainage (Chamber)":       "Drainage (Chamber)",
    "Duster":                   "Duster",
    "Electric Panel":           "Electric Panel",
    "Entrance Gate":            "Entrance Gate",
    "Fan":                      "Fan",
    "Floor Cleaning":           "Floor Cleaning",
    "Light Fixture":            "Light Fixture",
    "Mirror":                   "Mirror",
    "Pipe":                     "Pipe",
    "Power supply":             "Power supply",
    "Pump & Moter":             "Pump & Moter",
    "Signage Visibility":       "Signage Visibility",
    "Soap":                     "Soap",
    "Switches and Board":       "SwitchesAndBoard",       # renamed on disk (no spaces)
    "Toilet Brush":             "ToiletBrush",             # renamed on disk (no spaces)
    "Toilet Cleaner (Harpic)":  "Toilet Cleaner (Harpic)",
    "Toilet Encroachment":      "Toilet Encroachment",
    "WC Cleanliness":           "WC Cleanliness",
    # NOTE: no segmentation model currently exists on disk for these
    # (present in your detection map, absent here as of the 20-07-2026 listing):
    #   "Urinal", "Wall (Tile Cleaning)", "Wash Basin",
    #   "Waste Disposal Records", "Water Tank Connection", "TubeLight"
}


def build_labelme_json(label, polygon_points, image_filename, img_w, img_h):
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": polygon_points,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
                "mask": None,
            }
        ],
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": img_h,
        "imageWidth": img_w,
    }


def process_image(model, image_path, output_dir, conf=0.25):
    image = cv2.imread(image_path)
    if image is None:
        print(f"    [skip] could not read: {image_path}")
        return

    img_h, img_w = image.shape[:2]
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    results = model.predict(image_path, conf=conf, verbose=False)
    result = results[0]

    masks = result.masks
    if masks is None or masks.data is None or len(masks.data) == 0:
        print(f"    [no detections] {base_name}")
        return

    img_out_dir = os.path.join(output_dir, base_name)
    os.makedirs(img_out_dir, exist_ok=True)

    contour_preview = image.copy()

    for i, mask_tensor in enumerate(masks.data):
        mask = mask_tensor.cpu().numpy()
        mask = (mask * 255).astype(np.uint8)
        mask_resized = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

        cv2.imwrite(os.path.join(img_out_dir, f"mask_{i}.png"), mask_resized)

        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cv2.drawContours(contour_preview, contours, -1, (0, 255, 0), 2)

        isolated = cv2.bitwise_and(image, image, mask=mask_resized)
        ys, xs = np.where(mask_resized > 0)
        if len(xs) == 0 or len(ys) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        cropped_isolated = isolated[y1:y2 + 1, x1:x2 + 1]

        cls_id = int(result.boxes.cls[i]) if result.boxes is not None else -1
        # model.names can be a dict OR a list depending on export -- handle both
        if cls_id >= 0:
            names = model.names
            cls_name = names[cls_id] if isinstance(names, (list, tuple)) else names.get(cls_id, "obj")
        else:
            cls_name = "obj"
        conf_score = float(result.boxes.conf[i]) if result.boxes is not None else 0.0
        safe_cls = cls_name.replace(" ", "_")

        out_name = f"{safe_cls}_{i}_conf{conf_score:.2f}.png"
        cv2.imwrite(os.path.join(img_out_dir, out_name), cropped_isolated)

        epsilon = 0.002 * cv2.arcLength(contours[0], True)
        approx = cv2.approxPolyDP(contours[0], epsilon, True)
        polygon = approx.reshape(-1, 2).astype(np.float32)

        translated = polygon - [x1, y1]
        crop_w = x2 - x1 + 1
        crop_h = y2 - y1 + 1
        translated[:, 0] = np.clip(translated[:, 0], 0, crop_w - 1)
        translated[:, 1] = np.clip(translated[:, 1], 0, crop_h - 1)
        polygon_points = translated.tolist()

        json_name = f"{safe_cls}_{i}_conf{conf_score:.2f}.json"
        labelme_data = build_labelme_json(
            label=cls_name,
            polygon_points=polygon_points,
            image_filename=out_name,
            img_w=crop_w,
            img_h=crop_h,
        )
        with open(os.path.join(img_out_dir, json_name), "w") as f:
            json.dump(labelme_data, f, indent=2)

    cv2.imwrite(os.path.join(img_out_dir, "contour_preview.jpg"), contour_preview)
    print(f"    [done] {base_name}: {len(masks.data)} instance(s)")


def process_category(category, model_folder, input_dir, output_dir, conf):
    model_path = os.path.join(BASE_MODEL_PATH, model_folder, "weights", "best.pt")
    category_input_dir = os.path.join(input_dir, category)
    category_output_dir = os.path.join(output_dir, category)

    if not os.path.isdir(category_input_dir):
        print(f"[skip] no input subfolder for '{category}' at {category_input_dir}")
        return

    if not os.path.exists(model_path):
        print(f"[warn] no trained model found for '{category}' at {model_path} -- skipping")
        return

    image_files = [
        f for f in sorted(os.listdir(category_input_dir))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ]
    if not image_files:
        print(f"[skip] no images in {category_input_dir}")
        return

    print(f"\n=== {category} ({len(image_files)} images) ===")
    model = YOLO(model_path)
    os.makedirs(category_output_dir, exist_ok=True)

    for fname in image_files:
        image_path = os.path.join(category_input_dir, fname)
        print(f"  Processing: {fname}")
        process_image(model, image_path, category_output_dir, conf=conf)


def main(input_dir, output_dir, conf):
    os.makedirs(output_dir, exist_ok=True)

    processed = 0
    for category, model_folder in SEGMENTATION_MODEL_FOLDER.items():
        process_category(category, model_folder, input_dir, output_dir, conf)
        processed += 1

    print(f"\nAll done. Checked {processed} categories. Results in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default=r"D:\category_data_april\train\Cleaning Materials\train")
    parser.add_argument("--output_dir", default=r"D:\aprilpicturesegmentation\segmentation_output")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    main(args.input_dir, args.output_dir, args.conf)