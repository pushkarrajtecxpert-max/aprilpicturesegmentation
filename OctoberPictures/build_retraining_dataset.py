import json, glob, os, random, shutil, yaml
from ultralytics import YOLO

WEIGHTS = r"E:/AI/runs/classify/all_parameter_new/weights/seg-best.pt"
ANN     = r"E:\AI\OctoberPictures\ToAnnotate"
OUT     = r"E:\AI\OctoberPictures\retrain_dataset"
VAL_FRAC = 0.15

# CHECK these two match your original dataset's real folders
ORIG_TRAIN = r"D:\all_parameter_detection\YOLODataset\images\train"
ORIG_VAL   = r"D:\all_parameter_detection\YOLODataset\images\val"

random.seed(0)
m = YOLO(WEIGHTS)
print("task:", m.task)
names = m.names                                  # use the model's own class order
cid = {v: k for k, v in names.items()}
is_seg = m.task == "segment"

groups = {}                                      # split per class folder
for jf in glob.glob(os.path.join(ANN, "**", "*.json"), recursive=True):
    d = json.load(open(jf))
    img = os.path.join(os.path.dirname(jf), d["imagePath"])
    if os.path.exists(img):
        groups.setdefault(os.path.basename(os.path.dirname(jf)), []).append((img, d))

counts = {"train": 0, "val": 0}
for g, items in groups.items():
    random.shuffle(items)
    nval = max(1, int(len(items) * VAL_FRAC))
    for i, (img, d) in enumerate(items):
        split = "val" if i < nval else "train"
        W, H = d["imageWidth"], d["imageHeight"]
        lines = []
        for s in d["shapes"]:
            if s["label"] not in cid:
                print("Unknown label:", s["label"], img); continue
            pts = s["points"]
            if s["shape_type"] == "rectangle":
                (x1, y1), (x2, y2) = pts
                pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if len(pts) < 3: continue
            if is_seg:
                c = " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in pts)
                lines.append(f"{cid[s['label']]} {c}")
            else:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                bx, by = (min(xs)+max(xs))/2/W, (min(ys)+max(ys))/2/H
                bw, bh = (max(xs)-min(xs))/W, (max(ys)-min(ys))/H
                lines.append(f"{cid[s['label']]} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")
        di = os.path.join(OUT, "images", split); dl = os.path.join(OUT, "labels", split)
        os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
        shutil.copy2(img, di)
        open(os.path.join(dl, os.path.splitext(os.path.basename(img))[0] + ".txt"), "w").write("\n".join(lines))
        counts[split] += 1
print(counts)

cfg = {
    "train": [ORIG_TRAIN, os.path.join(OUT, "images", "train")],
    "val":   [ORIG_VAL,   os.path.join(OUT, "images", "val")],
    "names": dict(names),
}
yaml.safe_dump(cfg, open(os.path.join(OUT, "dataset.yaml"), "w"), sort_keys=False, allow_unicode=True)