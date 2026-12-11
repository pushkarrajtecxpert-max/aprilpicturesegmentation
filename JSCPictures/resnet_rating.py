import os
import re
import json

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

RESNET_ROOT = os.environ.get("RESNET_MODEL_ROOT", r"D:\Sachin\Sep-2026_Resnet")
CKPT_NAME = "resnet50_best.pth"
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Must match the transforms used in training / your gradcam script
_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _key(name):
    """'Floor Marble/Tiles' and 'Floor Marble_Tiles' -> same key."""
    s = str(name).lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", s)


def _scan_folders():
    index = {}
    if not os.path.isdir(RESNET_ROOT):
        print(f"RESNET_ROOT not found: {RESNET_ROOT}")
        return index
    for d in os.listdir(RESNET_ROOT):
        full = os.path.join(RESNET_ROOT, d)
        if os.path.isdir(full) and d.endswith("_model"):
            index[_key(d[:-len("_model")])] = (d[:-len("_model")], full)
    return index


FOLDER_INDEX = _scan_folders()
_cache = {}  # parameter key -> (model, class_names) or None


def _class_names_from_ckpt(ckpt):
    for k in ("class_names", "classes", "idx_to_class", "class_to_idx"):
        v = ckpt.get(k) if isinstance(ckpt, dict) else None
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            return list(v)
        if isinstance(v, dict):
            items = list(v.items())
            if all(isinstance(a, int) for a, _ in items):          # idx -> name
                return [n for _, n in sorted(items)]
            return [n for n, _ in sorted(items, key=lambda x: x[1])]  # name -> idx
    return None


def _class_names_from_files(folder, base_name):
    for fn in ("class_names.json", "classes.json", "labels.json", "class_to_idx.json"):
        p = os.path.join(folder, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                v = json.load(f)
            if isinstance(v, list):
                return v
            if isinstance(v, dict):
                items = list(v.items())
                if all(str(a).isdigit() for a, _ in items):
                    return [n for _, n in sorted(items, key=lambda x: int(x[0]))]
                return [n for n, _ in sorted(items, key=lambda x: x[1])]
    for fn in ("class_names.txt", "classes.txt", "labels.txt"):
        p = os.path.join(folder, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return [ln.strip() for ln in f if ln.strip()]
    # fallback: sorted subfolders of the training split (ImageFolder order)
    split_train = os.path.join(os.path.dirname(folder), f"{base_name}_split", "train")
    if os.path.isdir(split_train):
        return sorted(d for d in os.listdir(split_train)
                      if os.path.isdir(os.path.join(split_train, d)))
    return None


def _load(parameter):
    entry = FOLDER_INDEX.get(_key(parameter))
    if entry is None:
        return None
    base_name, folder = entry
    path = os.path.join(folder, CKPT_NAME)
    if not os.path.exists(path):
        print(f"[resnet] no {CKPT_NAME} in {folder}")
        return None

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    if isinstance(ckpt, nn.Module):                      # whole model was saved
        model = ckpt
        names = _class_names_from_files(folder, base_name)
    else:
        state = ckpt
        if isinstance(ckpt, dict):
            for k in ("model_state_dict", "state_dict", "model"):
                if k in ckpt and isinstance(ckpt[k], dict):
                    state = ckpt[k]
                    break
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        if "fc.weight" not in state:
            fc_keys = [k for k in state if k.startswith("fc")]
            print(f"[resnet] {parameter}: unexpected head layout, fc keys: {fc_keys}")
            return None
        num_classes = state["fc.weight"].shape[0]
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(state)
        names = _class_names_from_ckpt(ckpt) or _class_names_from_files(folder, base_name)

    if not names:
        print(f"[resnet] {parameter}: class names not found (checkpoint, json/txt, or _split/train)")
        return None

    model.to(DEVICE).eval()
    print(f"[resnet] loaded {parameter}: classes={names}")
    return model, names


def get_resnet(parameter):
    k = _key(parameter)
    if k not in _cache:
        _cache[k] = _load(parameter)
    return _cache[k]


def predict_rating_for_parameter(parameter, image_np):
    """Same signature/return as the old YOLO version: (rating, confidence)."""
    if not parameter:
        return None, None
    loaded = get_resnet(parameter)
    if loaded is None:
        return None, None
    model, names = loaded
    x = _transform(Image.fromarray(image_np)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax())
    return names[idx], float(probs[idx])


def preload_all():
    for key, (base_name, _) in FOLDER_INDEX.items():
        get_resnet(base_name)