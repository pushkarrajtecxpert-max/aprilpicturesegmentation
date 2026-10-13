from ultralytics import YOLO

model = YOLO("D:/top_accuracy_training/runs/classify/Electrical_model/weights/best.pt")
model.export(format="onnx", imgsz=416, opset=12)