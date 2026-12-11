import argparse
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms
from .config import load_config, ensure_output

def load_model(checkpoint_path, cfg, device):
    arch = cfg["resnet"]["architecture"]
    if arch != "resnet18":
        raise ValueError("Starter adapter currently supports resnet18. Add the exact architecture used for training.")
    model = models.resnet18(weights=None)
    classes = cfg["resnet"]["class_names"]
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))

    checkpoint = torch.load(checkpoint_path, map_location=device)
    key = cfg["resnet"].get("checkpoint_state_key", "state_dict")
    state = checkpoint if key in (None, "null", "") else checkpoint[key]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, classes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, help="Image file or directory")
    args = parser.parse_args()

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() and cfg["inference"]["device"] != "cpu" else "cpu"
    model, classes = load_model(args.model, cfg, device)
    size = int(cfg["resnet"]["image_size"])
    preprocess = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    source = Path(args.source)
    images = [source] if source.is_file() else [
        p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    rows = []
    for path in images:
        try:
            image = Image.open(path).convert("RGB")
            tensor = preprocess(image).unsqueeze(0).to(device)
            with torch.inference_mode():
                probabilities = torch.softmax(model(tensor), dim=1)[0]
            idx = int(probabilities.argmax())
            rows.append({
                "image": str(path),
                "predicted_class": classes[idx],
                "confidence": float(probabilities[idx])
            })
        except Exception as exc:
            rows.append({"image": str(path), "error": str(exc)})
    output = ensure_output(cfg) / "predictions" / "resnet_predictions.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Predicted {len(rows)} images. Results: {output}")

if __name__ == "__main__":
    main()
