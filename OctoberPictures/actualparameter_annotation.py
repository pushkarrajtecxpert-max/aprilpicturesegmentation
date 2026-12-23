import os, re, json, shutil
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO

# ---------- paths (edit these) ----------
CSV  = r"D:\SeptemberPictures\dataset_export (1)_csv.csv"
SRC  = r"D:\SeptemberPictures\sorted_by_parameter_rating_domain"
OUT  = r"D:\SeptemberPictures\sorted_by_parameter_rating_domain\DATASETToAnnotate\by_actual"
RUNS = r"D:\aprilpicturesegmentation\top_accuracy_training_segmentation\runs\segment"
COMBINED = os.path.join(RUNS, "all_parameter_new", "weights", "seg-best.pt")

CONF = 0.15
DRY_RUN = False                # False = write LabelMe images and JSON files
FALLBACK_TO_COMBINED = True    # if specialist finds nothing, try the combined model

def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())

# ActualParameter -> (specialist run folder or None, allowed final labels or None = all)
# Final labels must be the combined model's class names.
TARGETS = {
    "Light Fixture":                 ("Light Fixture",      None),                  # check classes in output
    "Bin":                           ("Bin",                {"Bin"}),
    "WC Condition":                  ("WC Cleanliness",     None),                  # assumption, verify
    "Wall Tiles":                    ("Wall Tile",          None),
    "Drainage (Pipe)":               (None,                 {"Pipe"}),
    "Wash Basin":                    ("Wash Basin",         {"Wash Basin"}),
    "JSC Name & Code Plate / Board": (None,                 {"Board"}),             # assumption, verify
    "Floor Marble/Tiles":            (None,                 {"Floor"}),
    "Drainage (Chamber)":            ("Drainage (Chamber)", None),
    "Fan":                           ("Fan",                {"Fan"}),
    "Electric Panel":                ("SwitchesAndBoard",   {"Electric Panel"}),
    "Signage Visibility":            (None,                 {"Signage Visibility"}),
    "Switches and Board":            ("SwitchesAndBoard",   {"Switches and Board"}),
    "Entrance Gate":                 ("Entrance Gate",      {"Entrance Gate"}),
    "Water Tank Connection":         (None,                 {"Water Tank Connection"}),
}
ALIAS = {"switchboard": "Switches and Board"}   # specialist class names that differ

# ---------- setup ----------
combined = YOLO(COMBINED)
by_norm = {norm(n): n for n in combined.names.values()}
cache = {}
def load(path):
    if not os.path.exists(path): return None
    if path not in cache: cache[path] = YOLO(path)
    return cache[path]

def to_label(raw):
    return by_norm.get(norm(raw)) or ALIAS.get(norm(raw)) or raw

def simplify(poly):
    pts = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    a = cv2.approxPolyDP(pts, 0.002 * cv2.arcLength(pts, True), True).reshape(-1, 2)
    return a if len(a) >= 3 else pts.reshape(-1, 2)

def predict(model, img, allowed):
    r = model(img, conf=CONF, verbose=False)[0]
    shapes, unmapped = [], set()
    if r.masks is not None:
        for poly, c, s in zip(r.masks.xy, r.boxes.cls, r.boxes.conf):
            raw = model.names[int(c)]
            lab = to_label(raw)
            if lab not in by_norm.values(): unmapped.add(raw)
            if allowed and lab not in allowed: continue
            if len(poly) < 3: continue
            shapes.append({"label": lab, "points": simplify(poly).tolist(),
                           "group_id": None, "shape_type": "polygon", "flags": {},
                           "description": f"conf {float(s):.2f}"})
    return shapes, r.orig_shape, unmapped

# Annotate every image under SRC, grouping by its immediate parameter folder.
# Expected layout: SRC/domain/parameter/rating/image.jpg. Images in other
# layouts are grouped by their parent folder.
rows, warnings = [], set()
os.makedirs(OUT, exist_ok=True)
if not DRY_RUN:
    open(os.path.join(OUT, "classes.txt"), "w").write(
        "\n".join(combined.names[i] for i in sorted(combined.names)))

groups = {}
for root, dirs, files in os.walk(SRC):
    dirs[:] = [d for d in dirs
               if d != "DATASETToAnnotate"
               and os.path.abspath(os.path.join(root, d)) != os.path.abspath(OUT)]
    rel = os.path.relpath(root, SRC)
    parts = [] if rel == "." else rel.split(os.sep)
    if len(parts) >= 2 and parts[0] != "DATASETToAnnotate":
        param = parts[1]
    elif parts:
        param = parts[-1]
    else:
        param = os.path.basename(SRC)
    for name in files:
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            groups.setdefault(param, []).append(os.path.join(root, name))

for param, paths in sorted(groups.items()):
    run, allowed = TARGETS.get(param, (None, None))
    spec = load(os.path.join(RUNS, run, "weights", "best.pt")) if run else None
    if run and spec is None:
        print(f"[warn] no weights for '{run}', using combined for '{param}'")
    primary = spec or combined
    print(f"\n== {param}  ({len(paths)} images)  model={run or 'combined'}  "
          f"classes={list(primary.names.values())}")
    safe = re.sub(r'[\\/:*?"<>|&]', "-", param).replace(" ", "_")
    dst = os.path.join(OUT, safe)
    n_local = n_draft = 0
    for path in paths:
        filename = os.path.basename(path)
        status, nshapes = "ok", 0
        n_local += 1
        js = os.path.join(dst, os.path.splitext(filename)[0] + ".json")
        if os.path.exists(js):
            status = "already_has_json"
        else:
            try:
                shapes, shp, unm = predict(primary, path, allowed)
                if not shapes and FALLBACK_TO_COMBINED and allowed and primary is not combined:
                    shapes, shp, unm2 = predict(combined, path, allowed)
                    unm |= unm2
                warnings |= unm
                if shapes:
                    n_draft += 1; nshapes = len(shapes); status = "drafted"
                else:
                    status = "no_draft"
                if not DRY_RUN:
                    os.makedirs(dst, exist_ok=True)
                    shutil.copy2(path, os.path.join(dst, filename))
                    json.dump({"version": "5.5.0", "flags": {}, "shapes": shapes,
                               "imagePath": filename, "imageData": None,
                               "imageHeight": shp[0], "imageWidth": shp[1]},
                              open(js, "w"), indent=2)
            except Exception as e:
                status = f"error: {e}"
        rows.append({"ActualParameter": param, "file": filename,
                     "source": path, "status": status, "shapes": nshapes})
    print(f"   images {n_local}   drafted {n_draft}/{n_local}")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "draft_report.csv"), index=False)
if warnings:
    print("\n[warn] specialist labels NOT in combined model classes:", sorted(warnings))
if rows:
    print("\n", pd.DataFrame(rows).groupby(["ActualParameter", "status"]).size().unstack(fill_value=0))



