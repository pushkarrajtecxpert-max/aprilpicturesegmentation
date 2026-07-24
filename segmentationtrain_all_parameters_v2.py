from ultralytics import YOLO
import os

DATA_YAML = r"D:\all_parameter_detection\YOLODataset\dataset.yaml"

PROJECT_DIR = (
    r"D:\top_accuracy_training_detection_parameter\runs\detect"
)

MODEL_NAME = "all_parameter_detection_dataset"

model = YOLO("yolov8s.pt")

results = model.train(
    data=DATA_YAML,

    epochs=25,
    imgsz=640,

    batch=16,

    device="cpu",

    workers=0,

    cache=False,

    project=PROJECT_DIR,

    name=MODEL_NAME,

    exist_ok=True,

    lr0=0.001,

    lrf=0.01,

    patience=20,

    cos_lr=True,

    degrees=5,

    translate=0.05,

    scale=0.3,

    fliplr=0.5,

    mosaic=1.0
)

print("Training Complete")