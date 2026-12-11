from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ParameterPrediction(BaseModel):
    parameter: str
    confidence: float = Field(ge=0.0, le=1.0)
    section: Optional[str] = None
    category: Optional[str] = None
    domain: Optional[str] = None


class PredictionResponse(BaseModel):
    prediction_id: str
    predicted_parameter: str
    predicted_rating: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    rating_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    predicted_parameters_top3: list[ParameterPrediction]
    detected_objects_top3: list[str]
    auditor_confirmed_parameter: Optional[str] = None
    auditor_confirmed_rating: Optional[str] = None
    auditor_confirmed_by: Optional[str] = None


class AuditorConfirmationRequest(BaseModel):
    auditor_confirmed_parameter: str = Field(min_length=1, max_length=200)
    auditor_confirmed_rating: str = Field(min_length=1, max_length=200)
    auditor_confirmed_by: str = Field(min_length=1, max_length=200)


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str
