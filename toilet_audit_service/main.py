from __future__ import annotations

import io
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from .config import Settings
from .database import ReadOnlySqlRepository
from .inference import YoloInferenceService
from .logging_config import configure_logging
from .schemas import AuditorConfirmationRequest, PredictionResponse


settings = Settings.from_env()
logger = configure_logging()
inference = YoloInferenceService(
    settings.segmentation_model_path,
    settings.rating_model_dir,
    settings.confidence_threshold,
    settings.imgsz,
)
sql_repository = ReadOnlySqlRepository(settings.sql_connection_string)
confirmations: dict[str, AuditorConfirmationRequest] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if inference.segmentation_model_path.is_file():
        try:
            inference.load()
            logger.info("YOLO model loaded", extra={"model": str(inference.segmentation_model_path)})
        except Exception:
            logger.exception("YOLO model load failed")
    else:
        logger.warning(
            "YOLO model unavailable",
            extra={"model": str(inference.segmentation_model_path)},
        )
    yield


app = FastAPI(
    title="Toilet Audit AI Inference API",
    version="1.0.0",
    description="YOLO inference for toilet audit parameters and ratings.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled request failure", extra={"request_id": request_id})
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "message": "The request could not be completed.",
                "request_id": request_id,
            },
        )
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Request validation failed.",
            "request_id": request_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "message": detail, "request_id": request_id},
    )


@app.get("/health")
async def health():
    return {
        "status": "ready" if inference.ready else "degraded",
        "model_loaded": inference.ready,
        "model_path": str(inference.segmentation_model_path),
        "sql_configured": bool(settings.sql_connection_string),
    }


@app.get("/model")
async def model_metadata():
    return {
        "model_path": str(inference.segmentation_model_path),
        "model_loaded": inference.ready,
        "confidence_threshold": settings.confidence_threshold,
        "image_size": settings.imgsz,
    }


def validate_image(content: bytes, content_type: str | None) -> None:
    if content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Unsupported image type.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds the configured size limit.")
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image.")


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    section: str | None = Form(None),
    category: str | None = Form(None),
    domain: str | None = Form(None),
):
    content = await file.read(settings.max_upload_bytes + 1)
    validate_image(content, file.content_type)
    if not inference.ready:
        raise HTTPException(status_code=503, detail="Inference model is not available.")
    result = inference.predict(content, section, category, domain)
    if result["predicted_parameter"] is None:
        raise HTTPException(status_code=422, detail="No parameter could be predicted.")

    applicable = sql_repository.parameter_is_applicable(result["predicted_parameter"])
    if applicable is False:
        raise HTTPException(status_code=422, detail="The predicted parameter is not applicable.")

    prediction_id = uuid.uuid4().hex
    response = PredictionResponse(
        prediction_id=prediction_id,
        predicted_parameter=result["predicted_parameter"],
        predicted_rating=result["predicted_rating"],
        confidence=float(result["confidence"]),
        rating_confidence=result["rating_confidence"],
        predicted_parameters_top3=result["predicted_parameters_top3"],
        detected_objects_top3=result["detected_objects_top3"],
    )
    logger.info(
        "Prediction completed",
        extra={
            "request_id": getattr(request.state, "request_id", None),
            "prediction_id": prediction_id,
            "predicted_parameter": response.predicted_parameter,
        },
    )
    return response


@app.put("/predictions/{prediction_id}/auditor-confirmation")
async def confirm_prediction(prediction_id: str, confirmation: AuditorConfirmationRequest):
    confirmations[prediction_id] = confirmation
    return {
        "prediction_id": prediction_id,
        "auditor_confirmed_parameter": confirmation.auditor_confirmed_parameter,
        "auditor_confirmed_rating": confirmation.auditor_confirmed_rating,
        "auditor_confirmed_by": confirmation.auditor_confirmed_by,
        "persistent": False,
        "message": "Confirmation recorded in process memory; SQL persistence is not enabled.",
    }
