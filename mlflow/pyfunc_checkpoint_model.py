"""Code-based MLflow model wrapper for YOLO and project ResNet50 checkpoints."""

import json
from typing import Any

import mlflow
import pandas as pd


class ProjectCheckpointModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        with open(context.artifacts["metadata"], encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        self.family = metadata["family"]

        if self.family == "resnet":
            import torch
            import torch.nn as nn
            from torchvision import models, transforms

            checkpoint = torch.load(
                context.artifacts["weights"],
                map_location="cpu",
                weights_only=True,
            )
            state_dict = checkpoint.get("model_state_dict")
            self.class_names = checkpoint.get("class_names")
            num_classes = checkpoint.get("num_classes")
            image_size = checkpoint.get("image_size", 224)
            if state_dict is None or self.class_names is None or num_classes is None:
                raise ValueError(
                    "ResNet checkpoint must contain model_state_dict, "
                    "class_names, and num_classes."
                )
            if len(self.class_names) != int(num_classes):
                raise ValueError("ResNet num_classes does not match class_names.")

            self.model = models.resnet50(weights=None)
            self.model.fc = nn.Linear(self.model.fc.in_features, int(num_classes))
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()
            if isinstance(image_size, (tuple, list)):
                image_size = tuple(int(value) for value in image_size)
            else:
                image_size = (int(image_size), int(image_size))
            self.preprocess = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            self.torch = torch
            return

        if self.family != "ultralytics_yolo":
            raise ValueError(f"Unsupported checkpoint family: {self.family}")
        from ultralytics import YOLO

        self.model = YOLO(context.artifacts["weights"])

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        if "image_path" not in model_input.columns:
            raise ValueError("Model input must contain an 'image_path' column.")

        if self.family == "resnet":
            return self._predict_resnet(model_input)
        return self._predict_yolo(model_input, params)

    def _predict_yolo(self, model_input, params):
        confidence = float((params or {}).get("confidence", 0.25))
        rows = []
        for image_path in model_input["image_path"]:
            result = self.model.predict(
                source=str(image_path),
                conf=confidence,
                save=False,
                verbose=False,
            )[0]
            predictions = []
            if result.probs is not None:
                class_id = int(result.probs.top1)
                predictions.append({
                    "class_name": result.names[class_id],
                    "class_id": class_id,
                    "confidence": float(result.probs.top1conf),
                })
            elif result.boxes is not None:
                for index, box in enumerate(result.boxes):
                    class_id = int(box.cls.item())
                    predictions.append({
                        "class_name": result.names[class_id],
                        "class_id": class_id,
                        "confidence": float(box.conf.item()),
                        "bbox_xyxy": [
                            float(value) for value in box.xyxy[0].tolist()
                        ],
                        "has_segmentation_mask": (
                            result.masks is not None
                            and index < len(result.masks.data)
                        ),
                    })
            rows.append({
                "image_path": str(image_path),
                "task": self.model.task,
                "predictions_json": json.dumps(predictions, ensure_ascii=False),
            })
        return pd.DataFrame(rows)

    def _predict_resnet(self, model_input):
        from PIL import Image

        rows = []
        for image_path in model_input["image_path"]:
            with Image.open(image_path) as image:
                tensor = self.preprocess(image.convert("RGB")).unsqueeze(0)
            with self.torch.inference_mode():
                probabilities = self.torch.softmax(self.model(tensor), dim=1)[0]
                confidence, index = self.torch.max(probabilities, dim=0)
            class_index = int(index.item())
            rows.append({
                "image_path": str(image_path),
                "task": "classification",
                "predictions_json": json.dumps([{
                    "class_name": self.class_names[class_index],
                    "class_id": class_index,
                    "confidence": float(confidence.item()),
                }], ensure_ascii=False),
            })
        return pd.DataFrame(rows)


mlflow.models.set_model(ProjectCheckpointModel())
