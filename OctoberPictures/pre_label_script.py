import glob, json, os, re
from ultralytics import YOLO

RUNS     = r"D:\top_accuracy_training_segmentation\runs\segment"
COMBINED = os.path.join(RUNS, "all_parameter_new", "weights", "seg-best.pt")
ANN      = r"E:\AI\OctoberPictures\ToAnnotate\1_fallback"
CONF     = 0.15
DRY_RUN  = True            # first run: report only

def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())

# annotation folder -> specialist run folder (None = use the combined model)
MAP = {
    "Light_Fixture":                  "Light Fixture",
    "Bin":                            "Bin",
    "Fan":                            "Fan",
    "Wash_Basin":                     "Wash Basin",
    "Wall_Tiles":                     "Wall Tile",
    "Drainage_(Chamber)":             "Drainage (Chamber)",
    "Entrance_Gate":                  "Entrance Gate",
    "Switches_and_Board":             "SwitchesAndBoard",
    "Drainage_(Pipe)":                None,
    "JSC_Name_&_Code_Plate_-_Board":  None,
    "Electric_Panel":                 None,
}

combined = YOLO(COMBINED)
print("combined task:", combined.task)
by_norm = {norm(n): n for n in combined.names.values()}
cache = {}

def get_model(run):
    if run is None:
        return combined, COMBINED
    w = os.path.join(RUNS, run, "weights", "best.pt")
    if not os.path.exists(w):
        return None, w
    cache.setdefault(w, YOLO(w))
    return cache[w], w

for folder, run in MAP.items():
    imgs_dir = os.path.join(ANN, folder)
    if not os.path.isdir(imgs_dir):
        print(f"[skip] {folder}: no annotation folder"); continue
    label = by_norm.get(norm(folder))
    if label is None:
        print(f"[skip] {folder}: not a combined-model class. Classes: {list(combined.names.values())}"); continue
    model, w = get_model(run)
    if model is None:
        print(f"[skip] {folder}: missing {w}"); continue
    if model.task != "segment":
        print(f"[skip] {folder}: task is '{model.task}'"); continue

    names = model.names
    keep = {i for i, n in names.items() if norm(n) == norm(label)}
    if not keep and len(names) == 1:
        keep = set(names)
    if not keep:
        print(f"[skip] {folder}: no class matching '{label}' in {list(names.values())}"); continue

    imgs = [p for p in glob.glob(os.path.join(imgs_dir, "*"))
            if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    done = found = 0
    for img in imgs:
        js = os.path.splitext(img)[0] + ".json"
        if os.path.exists(js):
            continue
        done += 1
        r = model(img, conf=CONF, verbose=False)[0]
        if r.masks is None:
            continue
        shapes = [{"label": label, "points": p.tolist(), "group_id": None,
                   "shape_type": "polygon", "flags": {}}
                  for p, c in zip(r.masks.xy, r.boxes.cls)
                  if int(c) in keep and len(p) >= 3]
        if not shapes:
            continue
        found += 1
        if not DRY_RUN:
            json.dump({"version": "5.5.0", "flags": {}, "shapes": shapes,
                       "imagePath": os.path.basename(img), "imageData": None,
                       "imageHeight": r.orig_shape[0], "imageWidth": r.orig_shape[1]},
                      open(js, "w"), indent=2)
    src = "combined" if run is None else run
    print(f"{folder:32s} via {src:20s} drafted {found}/{done}")