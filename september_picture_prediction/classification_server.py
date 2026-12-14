"""
Tiny backend for resnet_test.html
  pip install fastapi uvicorn pillow torch torchvision python-multipart
  python resnet_server.py   ->  open http://127.0.0.1:8000
"""
import io, json
from pathlib import Path

import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse

RESNET_ROOT = Path(r"D:\Sachin\Sep-2026_Resnet")
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI()
_cache = {}

tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def list_weights():
    files = []
    for ext in ("*.pt", "*.pth"):
        files += RESNET_ROOT.rglob(ext)
    return sorted(files)


def find_classes(path: Path, ckpt):
    if isinstance(ckpt, dict):
        for k in ("classes", "class_names", "labels", "idx_to_class", "class_to_idx"):
            v = ckpt.get(k)
            if isinstance(v, (list, tuple)):
                return list(v)
            if isinstance(v, dict):
                if k == "class_to_idx":
                    return [c for c, _ in sorted(v.items(), key=lambda x: x[1])]
                return [v[i] if i in v else v[str(i)] for i in range(len(v))]
    for name in ("classes.json", "class_names.json", "labels.json", "class_to_idx.json"):
        p = path.parent / name
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, list):
                return d
            if isinstance(d, dict):
                try:
                    return [c for c, _ in sorted(d.items(), key=lambda x: int(x[1]))]
                except ValueError:
                    return [d[str(i)] for i in range(len(d))]
    for name in ("classes.txt", "labels.txt"):
        p = path.parent / name
        if p.exists():
            return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return None


def load_model(path: Path):
    key = str(path)
    if key in _cache:
        return _cache[key]
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, nn.Module):
        model = ckpt
    else:
        sd = ckpt
        if isinstance(ckpt, dict):
            for k in ("model_state_dict", "state_dict", "model"):
                if k in ckpt and isinstance(ckpt[k], (dict, nn.Module)):
                    sd = ckpt[k]
                    break
        if isinstance(sd, nn.Module):
            model = sd
        else:
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            model = models.resnet50(weights=None)
            if "fc.weight" in sd:
                model.fc = nn.Linear(2048, sd["fc.weight"].shape[0])
            elif "fc.1.weight" in sd:
                model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, sd["fc.1.weight"].shape[0]))
            else:
                raise ValueError("Unrecognised fc layer in checkpoint")
            model.load_state_dict(sd)
    model.to(DEVICE).eval()
    classes = find_classes(path, ckpt)
    _cache[key] = (model, classes)
    return _cache[key]


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("resnet_test.html"))


@app.get("/api/models")
def api_models():
    return [{"path": str(p), "label": str(p.relative_to(RESNET_ROOT))} for p in list_weights()]


@app.post("/api/predict")
async def api_predict(model_path: str = Form(...), image: UploadFile = File(...)):
    p = Path(model_path)
    if p not in list_weights():
        raise HTTPException(400, "Model not in allowed list")
    try:
        model, classes = load_model(p)
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
        with torch.no_grad():
            probs = torch.softmax(model(tfm(img).unsqueeze(0).to(DEVICE)), dim=1)[0]
        top = torch.topk(probs, min(5, len(probs)))
        return {
            "model": p.name,
            "predictions": [
                {"class": (classes[i] if classes and i < len(classes) else f"class_{i}"),
                 "index": int(i), "confidence": float(c)}
                for c, i in zip(top.values.tolist(), top.indices.tolist())
            ],
        }
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
