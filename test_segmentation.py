from ultralytics import YOLO

model = YOLO(r"D:/top_accuracy_training/runs/classify/all_parameter_new/weights/seg-best.pt")

results = model.predict(
    source=r"D:/aprilpicturesegmentation/sample_test_pictures/000df11e-262c-4745-ba93-33c25bb460a5.jpg",
    save=True,
    conf=0.25
)

print(results)