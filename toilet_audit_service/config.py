from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    segmentation_model_path: Path
    rating_model_dir: Path | None
    sql_connection_string: str | None
    confidence_threshold: float
    imgsz: int
    max_upload_bytes: int

    @classmethod
    def from_env(cls) -> "Settings":
        repository_root = Path(__file__).resolve().parents[1]
        model_path = Path(os.getenv(
            "TOILET_SEGMENTATION_MODEL_PATH",
            str(repository_root / "yolov8s-seg.pt"),
        ))
        rating_dir_value = os.getenv("TOILET_RATING_MODEL_DIR")
        return cls(
            segmentation_model_path=model_path.expanduser(),
            rating_model_dir=Path(rating_dir_value).expanduser() if rating_dir_value else None,
            sql_connection_string=os.getenv("TPM_SQL_CONN_STR"),
            confidence_threshold=float(os.getenv("TOILET_CONFIDENCE_THRESHOLD", "0.25")),
            imgsz=int(os.getenv("TOILET_INFERENCE_IMGSZ", "640")),
            max_upload_bytes=int(os.getenv("TOILET_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        )
