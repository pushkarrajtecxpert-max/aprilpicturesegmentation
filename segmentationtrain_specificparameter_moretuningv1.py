from ultralytics import YOLO
import os

#excel_path = "D:/aprilpicturedetection/parameter_run_detection.xlsx"

# Load Excel
#df = pd.read_excel(excel_path)
#valid_parameters = df[df["run"].str.lower() == "yes"]["parameters"].tolist()

#print("Parameters to train:", valid_parameters)



DATA_YAML = r"D:/AnnotatedSegmentation/Waste Disposal Records/YOLODataset/dataset.yaml"

PROJECT_DIR = (
    r"D:/top_accuracy_training_segmentation/runs/segment"
)

MODEL_NAME = "Waste Disposal Records"

model = YOLO("yolov8s-seg.pt")



results = model.train(
    data=DATA_YAML,

    epochs=10,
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