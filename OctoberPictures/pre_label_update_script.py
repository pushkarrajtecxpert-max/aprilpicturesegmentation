import glob, json, os, re
from collections import Counter
from ultralytics import YOLO

RUNS     = r"D:\top_accuracy_training_segmentation\runs\segment"
COMBINED = os.path.join(RUNS, "all_parameter_new", "weights", "seg-best.pt")
ANN      = r"E:\AI\OctoberPictures\ToAnnotate\1_fallback"
CONF     = 0.15
DRY_RUN  = True                      # set False to write JSON drafts

def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())

combined = YOLO(COMBINED)
by_norm = {norm(n): n for n in combined.names.values()}

# specialist class names that differ from the combined model's names
ALIAS = {"switchboard": "Switches and Board",
         "electricpanel": "Electric Panel",
         "drainagechamber": "Drainage chamber"}

# annotation folder -> (specialist run folder or None, allowed combined classes or None=any)
MAP = {
    "Light_Fixture":                 ("Light Fixture",      None),
    "Bin":                           ("Bin",                {"Bin"}),
    "Fan":                           ("Fan",                {"Fan"}),
    "Wash_Basin":                    ("Wash Basin",         {"Wash Basin"}),
    "Entrance_Gate":                 ("Entrance Gate",      {"Entrance Gate"}),
    "Electric_Panel":                ("SwitchesAndBoard",   {"Electric Panel"}),
    "Drainage_(Pipe)":               (None,                 {"Pipe"}),
    "JSC_Name_&_Code_Plate_-_Board": (None,                 {"Board"}),
}

models = {}
def load(run):
    p = COMBINED if run is None else os.path.join(RUNS, run, "weights", "best.pt")
    if not os.path.exists(p): return None
    models.setdefault(p, YOLO(p)); return models[p]

for folder, (run, allowed) in MAP.items():
    d = os.path.join(ANN, folder)
    if not os.path.isdir(d):
        print(f"[skip] {folder}: no annotation folder"); continue
    model = load(run)
    if model is None:
        print(f"[skip] {folder}: no weights for '{run}'"); continue
    print(f"{folder}: model classes = {list(model.names.values())}")

    imgs = [p for p in glob.glob(os.path.join(d, "*"))
            if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    done = found = 0; got = Counter(); unmapped = Counter()
    for img in imgs:
        js = os.path.splitext(img)[0] + ".json"
        if os.path.exists(js): continue
        done += 1
        r = model(img, conf=CONF, verbose=False)[0]
        if r.masks is None: continue
        shapes = []
        for poly, c, s in zip(r.masks.xy, r.boxes.cls, r.boxes.conf):
            raw = model.names[int(c)]
            lab = by_norm.get(norm(raw)) or ALIAS.get(norm(raw))
            if lab is None:
                unmapped[raw] += 1; continue
            if allowed and lab not in allowed: continue
            if len(poly) < 3: continue
            got[lab] += 1
            shapes.append({"label": lab, "points": poly.tolist(), "group_id": None,
                           "shape_type": "polygon", "flags": {},
                           "description": f"conf {float(s):.2f}"})
        if not shapes: continue
        found += 1
        if not DRY_RUN:
            json.dump({"version": "5.5.0", "flags": {}, "shapes": shapes,
                       "imagePath": os.path.basename(img), "imageData": None,
                       "imageHeight": r.orig_shape[0], "imageWidth": r.orig_shape[1]},
                      open(js, "w"), indent=2)
    print(f"  drafted {found}/{done}  labels={dict(got)}  unmapped={dict(unmapped)}")