from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .mapping import OBJECT_TO_PARAMETERS, RATING_MODEL_FOLDERS


class YoloInferenceService:
    def __init__(
        self,
        segmentation_model_path: Path,
        rating_model_dir: Path | None,
        confidence_threshold: float = 0.25,
        imgsz: int = 640,
    ) -> None:
        self.segmentation_model_path = segmentation_model_path
        self.rating_model_dir = rating_model_dir
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        self.segmentation_model: Any = None
        self.rating_models: dict[str, Any] = {}

    @property
    def ready(self) -> bool:
        return self.segmentation_model is not None

    def load(self) -> None:
        if not self.segmentation_model_path.is_file():
            raise FileNotFoundError(
                f"Segmentation model not found: {self.segmentation_model_path}"
            )
        from ultralytics import YOLO
        self.segmentation_model = YOLO(str(self.segmentation_model_path))

    def image_to_array(self, content: bytes) -> np.ndarray:
        image = Image.open(__import__("io").BytesIO(content))
        image = ImageOps.exif_transpose(image)
        return np.array(image.convert("RGB"))

    def _segment(self, image: np.ndarray) -> list[tuple[str, float]]:
        results = self.segmentation_model.predict(
            source=image,
            conf=self.confidence_threshold,
            imgsz=self.imgsz,
            verbose=False,
            save=False,
        )
        if not results or results[0].boxes is None:
            return []
        result = results[0]
        names = getattr(self.segmentation_model, "names", result.names)
        detections: list[tuple[str, float]] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            name = names[class_id] if isinstance(names, dict) else names[class_id]
            detections.append((str(name), confidence))
        return sorted(detections, key=lambda item: item[1], reverse=True)

    def predict(
        self,
        content: bytes,
        section: str | None = None,
        category: str | None = None,
        domain: str | None = None,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Inference model is not loaded")
        image = self.image_to_array(content)
        detected = self._segment(image)
        candidates: list[dict[str, Any]] = []
        for object_name, object_confidence in detected:
            for parameter, item_section, item_category, item_domain, prior in OBJECT_TO_PARAMETERS.get(object_name, []):
                candidates.append({
                    "parameter": parameter,
                    "section": item_section,
                    "category": item_category,
                    "domain": item_domain,
                    "confidence": float(object_confidence) * float(prior),
                })

        filtered = candidates
        if section or category or domain:
            hierarchy_filters = [
                lambda x: (section is None or x["section"] == section)
                and (category is None or x["category"] == category)
                and (domain is None or x["domain"] == domain),
                lambda x: (category is None or x["category"] == category)
                and (domain is None or x["domain"] == domain),
                lambda x: domain is None or x["domain"] == domain,
            ]
            for predicate in hierarchy_filters:
                matches = [candidate for candidate in candidates if predicate(candidate)]
                if matches:
                    filtered = matches
                    break

        best: dict[str, dict[str, Any]] = {}
        for candidate in filtered:
            existing = best.get(candidate["parameter"])
            if existing is None or candidate["confidence"] > existing["confidence"]:
                best[candidate["parameter"]] = candidate
        top = sorted(best.values(), key=lambda candidate: candidate["confidence"], reverse=True)[:3]

        if not top:
            return {
                "predicted_parameter": None,
                "confidence": 0.0,
                "predicted_rating": None,
                "rating_confidence": None,
                "predicted_parameters_top3": [],
                "detected_objects_top3": [name for name, _ in detected[:3]],
            }

        predicted_parameter = top[0]["parameter"]
        rating, rating_confidence = self._predict_rating(predicted_parameter, image)
        return {
            "predicted_parameter": predicted_parameter,
            "confidence": round(float(top[0]["confidence"]), 4),
            "predicted_rating": rating,
            "rating_confidence": rating_confidence,
            "predicted_parameters_top3": [
                {
                    "parameter": item["parameter"],
                    "confidence": round(float(item["confidence"]), 4),
                    "section": item["section"],
                    "category": item["category"],
                    "domain": item["domain"],
                }
                for item in top
            ],
            "detected_objects_top3": [name for name, _ in detected[:3]],
        }

    def _predict_rating(self, parameter: str, image: np.ndarray) -> tuple[str | None, float | None]:
        if self.rating_model_dir is None:
            return None, None
        folder = RATING_MODEL_FOLDERS.get(parameter)
        if not folder:
            return None, None
        model_path = self.rating_model_dir / folder / "weights" / "best.pt"
        if not model_path.is_file():
            return None, None
        try:
            model = self.rating_models.get(parameter)
            if model is None:
                from ultralytics import YOLO
                model = YOLO(str(model_path))
                self.rating_models[parameter] = model
            results = model.predict(source=image, verbose=False, save=False)
            if not results or results[0].probs is None:
                return None, None
            probs = results[0].probs
            class_id = int(probs.top1)
            names = results[0].names
            rating = names[class_id] if isinstance(names, dict) else names[class_id]
            return str(rating), round(float(probs.top1conf), 4)
        except Exception:
            return None, None
