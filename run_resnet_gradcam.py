import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import cm
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
HOT_THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Run Grad-CAM for a ResNet-50 checkpoint.")
    parser.add_argument("--image-path", type=Path, default=PROJECT_ROOT / "sample_test_pictures")
    parser.add_argument("--model-path", type=Path,
                        default=PROJECT_ROOT / "top_accuracy_training_resnet/Sep-2026_Resnet/Bin_model/resnet50_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "gradcam-output")
    parser.add_argument("--csv-path", type=Path, default=PROJECT_ROOT / "gradcam-output/results.csv")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--allow-unsafe-load", action="store_true",
                        help="Load a trusted checkpoint with torch.load(weights_only=False).")
    return parser.parse_args()


def load_model(path, allow_unsafe_load=False):
    if allow_unsafe_load:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = models.resnet50(weights=None, num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval(), ckpt["class_names"], ckpt["image_size"]


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda grad: setattr(self, "grads", grad))

    def __call__(self, tensor, class_idx=None):
        logits = self.model(tensor)
        probs = logits.softmax(1)[0]
        if class_idx is None:
            class_idx = int(probs.argmax())
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear",
                            align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().numpy(), class_idx, probs.detach().numpy()


def list_images(path):
    if path.is_file():
        return [path]
    return sorted(file for file in path.iterdir()
                  if file.suffix.lower() in IMAGE_EXTS)


def annotate(image_array, text):
    image = Image.fromarray((image_array * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 18], fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 255))
    return image


def main():
    args = parse_args()
    model_path = args.model_path.resolve()
    image_path = args.image_path.resolve()
    output_dir = args.output_dir.resolve()
    csv_path = args.csv_path.resolve()

    model, names, size = load_model(model_path, args.allow_unsafe_load)
    cam_fn = GradCAM(model, model.layer4[-1])
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    images = list_images(image_path)
    if args.max_images > 0:
        images = images[:args.max_images]
    if not images:
        raise SystemExit(f"No images found in {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in images:
        image = Image.open(image_path).convert("RGB")
        cam, idx, probs = cam_fn(tf(image).unsqueeze(0))
        confidence = float(probs[idx])
        label = names[idx] if confidence >= args.confidence else "Uncertain"
        ys, xs = np.unravel_index(cam.argmax(), cam.shape)
        hot_fraction = float((cam > HOT_THRESHOLD).mean())

        base = np.asarray(image.resize((size, size))) / 255.0
        overlay = (0.55 * base + 0.45 * cm.jet(cam)[..., :3]).clip(0, 1)
        text = f"{label} {confidence:.2f}  | " + " ".join(
            f"{name}={prob:.2f}" for name, prob in zip(names, probs))
        annotate(np.concatenate([base, overlay], axis=1), text).save(
            output_dir / f"{image_path.stem}_{image_path.suffix.lstrip('.')}_cam.png")

        rows.append({
            "image": image_path.name,
            "prediction": label,
            "top_class": names[idx],
            "confidence": round(confidence, 4),
            **{f"prob_{name}": round(float(prob), 4) for name, prob in zip(names, probs)},
            "cam_peak_x": int(xs),
            "cam_peak_y": int(ys),
            "cam_hot_area_frac": round(hot_fraction, 4),
        })
        print(f"{image_path.name}: {label} ({confidence:.3f}) hot_area={hot_fraction:.2%}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV written to {csv_path}")


if __name__ == "__main__":
    main()
