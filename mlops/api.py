from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from ultralytics import YOLO
import tempfile
import shutil

app = FastAPI(title="Toilet Audit Model API", version="1.0")
_loaded = {}

@app.get("/health")
def health():
    return {"status": "ok", "service": "toilet-audit-model-api"}

@app.post("/predict")
async def predict(model_path: str, task: str = "classify", file: UploadFile = File(...)):
    if task not in {"classify", "detect", "segment"}:
        raise HTTPException(status_code=400, detail="task must be classify, detect or segment")
    path = Path(model_path)
    if not path.exists() or path.suffix.lower() != ".pt":
        raise HTTPException(status_code=404, detail="Model path not found or not a .pt file")
    try:
        model = _loaded.setdefault(str(path.resolve()), YOLO(str(path), task=task))
        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = tmp.name
        results = model.predict(temp_path, conf=0.25, verbose=False)
        result = results[0]
        response = {"image": file.filename, "task": task, "predictions": []}
        if task == "classify" and result.probs is not None:
            idx = int(result.probs.top1)
            response["predictions"].append({
                "class": result.names[idx],
                "confidence": float(result.probs.top1conf)
            })
        elif result.boxes is not None:
            for box in result.boxes:
                idx = int(box.cls.item())
                response["predictions"].append({
                    "class": result.names[idx],
                    "confidence": float(box.conf.item()),
                    "xyxy": [float(x) for x in box.xyxy[0].tolist()]
                })
        Path(temp_path).unlink(missing_ok=True)
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
