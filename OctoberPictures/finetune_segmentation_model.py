from ultralytics import YOLO

model = YOLO(r"E:/AI/runs/classify/all_parameter_new/weights/seg-best.pt")

results = model.train(
    data=r"E:\AI\OctoberPictures\retrain_dataset\dataset.yaml",
    epochs=30,
    imgsz=640,            # use the same size the model was originally trained at
    batch=16,
    device=0,             # "cpu" only if you have no GPU
    workers=4,            # 0 only if you hit Windows dataloader errors
    cache=False,

    optimizer="AdamW",    # explicit, so lr0 is actually used
    lr0=0.0005,
    lrf=0.01,
    cos_lr=True,
    warmup_epochs=1,
    freeze=10,            # keep the backbone, adapt the head first
    patience=10,

    degrees=5, translate=0.05, scale=0.3, fliplr=0.5, mosaic=1.0,

    project=r"E:\AI\runs\segment",
    name="all_parameter_retrain_oct2026",
    exist_ok=False,
)
print("Training Complete")