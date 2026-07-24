"""
Convert LabelMe-style polygon JSONs into a YOLO segmentation dataset.

Walks INPUT_DIR recursively (e.g. segmentation_output/, where each image
has its own subfolder containing crop PNGs + matching JSONs), finds every
(image, json) pair, and writes out:

    OUTPUT_DIR/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt
        labels/val/*.txt
        classes.txt
        data.yaml

Each YOLO segmentation label line is:
    <class_id> x1 y1 x2 y2 ... xn yn
with all coordinates normalized to [0, 1] relative to that image's
width/height.

Usage:
    python labelme_to_yolo_seg.py --input_dir "D:\\aprilpicturesegmentation\\segmentation_output" --output_dir "D:\\yolo_seg_dataset" --val_split 0.15
"""

import os
import json
import shutil
import random
import argparse


def find_pairs(input_dir):
    """Find every (image_path, json_path) pair under input_dir, recursively."""
    pairs = []
    for root, _dirs, files in os.walk(input_dir):
        json_files = {f for f in files if f.lower().endswith(".json")}
        for jf in json_files:
            base = os.path.splitext(jf)[0]
            # Look for a matching image with the same base name
            img_match = None
            for f in files:
                if os.path.splitext(f)[0] == base and f.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_match = f
                    break
            if img_match:
                pairs.append((os.path.join(root, img_match), os.path.join(root, jf)))
            else:
                print(f"  [warn] no matching image for {os.path.join(root, jf)}")
    return pairs


def collect_classes(pairs):
    """First pass: gather all unique labels across every JSON, sorted for stable ids."""
    labels = set()
    for _img, jpath in pairs:
        with open(jpath, "r") as f:
            data = json.load(f)
        for shape in data.get("shapes", []):
            labels.add(shape["label"])
    return sorted(labels)


def convert_one(json_path, class_to_id):
    """Return list of YOLO-seg label lines for one JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)

    img_w = data["imageWidth"]
    img_h = data["imageHeight"]

    lines = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "polygon":
            continue
        points = shape["points"]
        if len(points) < 3:
            continue  # need at least a triangle

        class_id = class_to_id[shape["label"]]
        norm_coords = []
        for x, y in points:
            nx = min(max(x / img_w, 0.0), 1.0)
            ny = min(max(y / img_h, 0.0), 1.0)
            norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

        lines.append(f"{class_id} " + " ".join(norm_coords))

    return lines


def main(input_dir, output_dir, val_split, seed):
    random.seed(seed)

    print(f"Scanning {input_dir} for image/json pairs...")
    pairs = find_pairs(input_dir)
    if not pairs:
        print("No image/json pairs found. Nothing to convert.")
        return
    print(f"Found {len(pairs)} pairs.")

    classes = collect_classes(pairs)
    class_to_id = {name: i for i, name in enumerate(classes)}
    print(f"Classes found: {classes}")

    # Shuffle and split
    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * val_split)) if len(pairs) > 1 else 0
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]
    print(f"Train: {len(train_pairs)}  Val: {len(val_pairs)}")

    # Create output structure
    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

    def process_split(split_pairs, split_name):
        skipped = 0
        for img_path, json_path in split_pairs:
            lines = convert_one(json_path, class_to_id)
            if not lines:
                skipped += 1
                continue

            base = os.path.splitext(os.path.basename(img_path))[0]
            img_ext = os.path.splitext(img_path)[1]

            out_img_path = os.path.join(output_dir, "images", split_name, base + img_ext)
            out_lbl_path = os.path.join(output_dir, "labels", split_name, base + ".txt")

            shutil.copy2(img_path, out_img_path)
            with open(out_lbl_path, "w") as f:
                f.write("\n".join(lines) + "\n")
        return skipped

    train_skipped = process_split(train_pairs, "train")
    val_skipped = process_split(val_pairs, "val")

    if train_skipped or val_skipped:
        print(f"Skipped (no valid polygons): train={train_skipped}, val={val_skipped}")

    # classes.txt
    classes_path = os.path.join(output_dir, "classes.txt")
    with open(classes_path, "w") as f:
        f.write("\n".join(classes) + "\n")

    # data.yaml for Ultralytics
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {output_dir}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n")
        for i, name in enumerate(classes):
            f.write(f"  {i}: {name}\n")

    print(f"\nDone. Dataset written to: {output_dir}")
    print(f"  classes.txt -> {classes_path}")
    print(f"  data.yaml   -> {yaml_path}")
    print("\nTrain with:")
    print(f'  yolo segment train data="{yaml_path}" model=yolov8n-seg.pt epochs=100 imgsz=640')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="D:\\aprilpicturesegmentation\\segmentation_output")
    parser.add_argument("--output_dir", default="D:\\aprilpicturesegmentation\\yolo_seg_dataset")
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args.input_dir, args.output_dir, args.val_split, args.seed)