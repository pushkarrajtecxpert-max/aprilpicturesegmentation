import os
import shutil
import random
import yaml

BASE_DIR = r"D:\aprilarrangedimages\train"

OUTPUT_DIR = r"D:\all_parameter_detection_dataset"

VAL_SPLIT = 0.2

SUPPORTED_EXTS = (
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
)

PARAMETERS = [
    "Bin",
    "Bolting",
    "Current Earthing",
    "Door & Door Lock",
    "Door (Cleaning)",
    "Drainage (Chamber)",
    "Drainage (Pipe)",
    "Drainage (Slope)",
    "Electric Panel",
    "Fan",
    "Light Fixture",
    "Mirror",
    "Rain Water Pipe",
    "Signage Visibility",
    "Urinal Condition",
    "Wall (Tile Cleaning)",
    "Wall Finish (Plaster_Other)"
]

random.seed(42)

os.makedirs(os.path.join(OUTPUT_DIR, "images", "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "images", "val"), exist_ok=True)

os.makedirs(os.path.join(OUTPUT_DIR, "labels", "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "labels", "val"), exist_ok=True)

for class_id, parameter in enumerate(PARAMETERS):

    param_path = os.path.join(BASE_DIR, parameter)

    if not os.path.exists(param_path):
        continue

    images = []

    for root, dirs, files in os.walk(param_path):

        dirs[:] = [
            d for d in dirs
            if d.lower() not in ["cropped", "annotated"]
        ]

        for f in files:

            if f.lower().endswith(SUPPORTED_EXTS):

                images.append(
                    os.path.join(root, f)
                )

    random.shuffle(images)

    split_idx = int(len(images) * (1 - VAL_SPLIT))

    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for split_name, subset in [
        ("train", train_imgs),
        ("val", val_imgs)
    ]:

        for img_path in subset:

            img_name = (
                parameter.replace(" ", "_")
                + "_"
                + os.path.basename(img_path)
            )

            dst_img = os.path.join(
                OUTPUT_DIR,
                "images",
                split_name,
                img_name
            )

            shutil.copy2(img_path, dst_img)

            label_name = (
                os.path.splitext(img_name)[0]
                + ".txt"
            )

            dst_lbl = os.path.join(
                OUTPUT_DIR,
                "labels",
                split_name,
                label_name
            )

            with open(dst_lbl, "w") as f:

                f.write(
                    f"{class_id} "
                    "0.5 0.5 1.0 1.0\n"
                )

print("Dataset created.")


# -------------------------
# Create data.yaml
# -------------------------

yaml_data = {
    "path": OUTPUT_DIR,
    "train": "images/train",
    "val": "images/val",
    "nc": len(PARAMETERS),
    "names": PARAMETERS
}

yaml_path = os.path.join(
    OUTPUT_DIR,
    "data.yaml"
)

with open(yaml_path, "w") as f:
    yaml.dump(
        yaml_data,
        f,
        sort_keys=False
    )

print(f"data.yaml created: {yaml_path}")