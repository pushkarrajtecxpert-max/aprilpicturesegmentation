"""
Run a YOLO segmentation model on every image in a folder.
Splits output into two folders based on confidence threshold:
  - high_conf/  → instances with confidence >= CONF_THRESHOLD (default 0.80)
  - low_conf/   → instances with confidence <  CONF_THRESHOLD

Each folder contains per-image subfolders with:
  - mask_<i>.png              raw binary mask
  - contour_preview.jpg       image with all mask contours drawn
  - <class>_<i>_conf<n>.png  isolated cropped object
  - <class>_<i>_conf<n>.json LabelMe polygon annotation for the crop
"""

import os
import json
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

LABELME_VERSION  = "6.3.1"
CONF_THRESHOLD   = 0.80          # split threshold — edit here or use --threshold arg
IMAGE_EXTS       = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_labelme_json(label, polygon_points, image_filename, img_w, img_h):
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": [{
            "label":       label,
            "points":      polygon_points,
            "group_id":    None,
            "description": "",
            "shape_type":  "polygon",
            "flags":       {},
            "mask":        None,
        }],
        "imagePath":   image_filename,
        "imageData":   None,
        "imageHeight": img_h,
        "imageWidth":  img_w,
    }


def process_image(model, image_path, high_dir, low_dir, conf_detect, threshold):
    image = cv2.imread(image_path)
    if image is None:
        print(f"  [skip] could not read: {image_path}")
        return 0, 0

    img_h, img_w = image.shape[:2]
    base_name    = os.path.splitext(os.path.basename(image_path))[0]

    results = model.predict(image_path, conf=conf_detect, verbose=False)
    result  = results[0]

    masks = result.masks
    if masks is None or masks.data is None or len(masks.data) == 0:
        print(f"  [no detections] {base_name}")
        return 0, 0

    # Separate instances into high/low by confidence
    high_instances = []
    low_instances  = []

    for i, mask_tensor in enumerate(masks.data):
        conf_score = float(result.boxes.conf[i]) if result.boxes is not None else 0.0
        cls_id     = int(result.boxes.cls[i])    if result.boxes is not None else -1
        cls_name   = model.names.get(cls_id, "obj") if cls_id >= 0 else "obj"

        entry = dict(idx=i, mask_tensor=mask_tensor, conf=conf_score,
                     cls_id=cls_id, cls_name=cls_name)
        if conf_score >= threshold:
            high_instances.append(entry)
        else:
            low_instances.append(entry)

    # ── helper to save one set of instances into a target dir ──
    def save_instances(instances, target_root, label):
        if not instances:
            return
        out_dir = os.path.join(target_root, base_name)
        os.makedirs(out_dir, exist_ok=True)
        contour_preview = image.copy()

        for entry in instances:
            i          = entry["idx"]
            conf_score = entry["conf"]
            cls_name   = entry["cls_name"]
            safe_cls   = cls_name.replace(" ", "_")

            mask        = entry["mask_tensor"].cpu().numpy()
            mask        = (mask * 255).astype(np.uint8)
            mask_resized = cv2.resize(mask, (img_w, img_h),
                                      interpolation=cv2.INTER_NEAREST)

            # Save raw mask
            cv2.imwrite(os.path.join(out_dir, f"mask_{i}.png"), mask_resized)

            # Contours
            contours, _ = cv2.findContours(
                mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cv2.drawContours(contour_preview, contours, -1, (0, 255, 0), 2)

            # Isolated crop
            isolated = cv2.bitwise_and(image, image, mask=mask_resized)
            ys, xs   = np.where(mask_resized > 0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1 = int(xs.min()); x2 = int(xs.max())
            y1 = int(ys.min()); y2 = int(ys.max())
            cropped_isolated = isolated[y1:y2 + 1, x1:x2 + 1]

            out_name = f"{safe_cls}_{i}_conf{conf_score:.2f}.png"
            cv2.imwrite(os.path.join(out_dir, out_name), cropped_isolated)

            # LabelMe JSON with polygon in crop coordinate space
            epsilon  = 0.002 * cv2.arcLength(contours[0], True)
            approx   = cv2.approxPolyDP(contours[0], epsilon, True)
            polygon  = approx.reshape(-1, 2).astype(np.float32)
            translated = polygon - [x1, y1]
            crop_w, crop_h = x2 - x1 + 1, y2 - y1 + 1
            translated[:, 0] = np.clip(translated[:, 0], 0, crop_w - 1)
            translated[:, 1] = np.clip(translated[:, 1], 0, crop_h - 1)

            json_name    = f"{safe_cls}_{i}_conf{conf_score:.2f}.json"
            labelme_data = build_labelme_json(
                label          = cls_name,
                polygon_points = translated.tolist(),
                image_filename = out_name,
                img_w          = crop_w,
                img_h          = crop_h,
            )
            with open(os.path.join(out_dir, json_name), "w") as f:
                json.dump(labelme_data, f, indent=2)

        cv2.imwrite(os.path.join(out_dir, "contour_preview.jpg"), contour_preview)
        print(f"    [{label}] {base_name}: {len(instances)} instance(s)")

    save_instances(high_instances, high_dir, f"conf>={threshold:.0%}")
    save_instances(low_instances,  low_dir,  f"conf<{threshold:.0%}")

    return len(high_instances), len(low_instances)


def main(model_path, input_dir, output_dir, conf_detect, threshold):
    high_dir = os.path.join(output_dir, "high_conf")   # >= threshold
    low_dir  = os.path.join(output_dir, "low_conf")    # <  threshold
    os.makedirs(high_dir, exist_ok=True)
    os.makedirs(low_dir,  exist_ok=True)

    model = YOLO(model_path)

    image_files = [
        f for f in sorted(os.listdir(input_dir))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ]
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Model        : {model_path}")
    print(f"Input        : {input_dir}  ({len(image_files)} images)")
    print(f"Output       : {output_dir}")
    print(f"Threshold    : {threshold:.0%}  (>= → high_conf/,  < → low_conf/)")
    print(f"Detect conf  : {conf_detect}  (minimum confidence to detect at all)")
    print("─" * 55)

    total_high = total_low = 0

    for fname in image_files:
        print(f"→ {fname}")
        h, l = process_image(
            model      = model,
            image_path = os.path.join(input_dir, fname),
            high_dir   = high_dir,
            low_dir    = low_dir,
            conf_detect= conf_detect,
            threshold  = threshold,
        )
        total_high += h
        total_low  += l

    print("\n" + "═" * 55)
    print(f"✅ Done.")
    print(f"   high_conf/ (≥{threshold:.0%})  :  {total_high} instances")
    print(f"   low_conf/  (<{threshold:.0%})  :  {total_low}  instances")
    print(f"   Results → {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
        default=r"D:\top_accuracy_training_segmentation\runs\segment\WC Cleanliness\weights\best.pt")
    parser.add_argument("--input_dir",
        default=r"D:\aprilpicturesegmentation\sample_test_pictures")
    parser.add_argument("--output_dir",
        default=r"D:\aprilpicturesegmentation\segmentation_output")
    parser.add_argument("--conf",      type=float, default=0.25,
        help="Minimum confidence for detection (default 0.25)")
    parser.add_argument("--threshold", type=float, default=CONF_THRESHOLD,
        help="Split threshold: >= goes to high_conf/, < goes to low_conf/ (default 0.80)")
    args = parser.parse_args()

    main(args.model, args.input_dir, args.output_dir, args.conf, args.threshold)