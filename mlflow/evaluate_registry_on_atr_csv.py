"""Evaluate parameter-specific MLflow Registry models against ATR CSV images."""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

import mlflow
import pandas as pd
from PIL import Image, ImageOps
from mlflow.tracking import MlflowClient


DEFAULT_CSV = (
    Path(__file__).parents[1]
    / "OctoberPictures"
    / "ATRPictures"
    / "ATR_csv.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("atr_registry_evaluation")
IMAGE_COLUMN = "atr_photo1"
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
MAX_SOURCE_PIXELS = 25_000_000
REQUEST_TIMEOUT_SECONDS = 45
INFERENCE_BATCH_SIZE = 8


@dataclass(frozen=True)
class EvaluationModel:
    name: str
    version: str
    run_id: str | None
    task: str
    family: str
    role: str
    parameter: str | None
    source_relative_path: str
    status: str
    skip_reason: str | None = None

    @property
    def key(self) -> str:
        return f"{self.name}:{self.version}"


def normalize_label(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", normalized.casefold())


def checkpoint_parameter(source_relative_path: str) -> str:
    parts = Path(source_relative_path.replace("\\", "/")).parts
    try:
        model_folder = parts[parts.index("weights") - 1]
    except (ValueError, IndexError):
        return ""
    return re.sub(r"(?:_split)?_model$", "", model_folder, flags=re.IGNORECASE)


def match_parameter(
    checkpoint_name: str,
    parameter_names: set[str],
) -> tuple[str | None, str | None]:
    exact = {name.casefold(): name for name in parameter_names}
    if checkpoint_name.casefold() in exact:
        return exact[checkpoint_name.casefold()], None

    normalized_matches = [
        name
        for name in parameter_names
        if normalize_label(name) == normalize_label(checkpoint_name)
    ]
    if len(normalized_matches) == 1:
        return normalized_matches[0], None
    if len(normalized_matches) > 1:
        return None, "Parameter label is ambiguous in the CSV."
    return None, "No matching ParameterName exists in the CSV."


def safe_blob_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    hostname = (parsed.hostname or "").casefold()
    if (
        parsed.scheme.casefold() != "https"
        or not hostname.endswith(".blob.core.windows.net")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
    ):
        raise ValueError("ATR image URL must be an HTTPS Azure Blob Storage URL.")
    return urlunsplit((
        "https",
        parsed.netloc,
        quote(parsed.path, safe="/%:@"),
        parsed.query,
        "",
    ))


def read_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))
    except UnicodeDecodeError:
        with csv_path.open(encoding="cp1252", newline="") as source:
            return list(csv.DictReader(source))


class SafeBlobRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        safe_blob_url(new_url)
        return super().redirect_request(
            request, response, code, message, headers, new_url
        )


def download_resized_image(
    image_url: str,
    destination: Path,
    max_image_side: int,
) -> tuple[int, int]:
    normalized_url = safe_blob_url(image_url)
    opener = build_opener(SafeBlobRedirectHandler())
    request = Request(
        normalized_url,
        headers={"User-Agent": "ATR-MLflow-Evaluator/1.0"},
    )
    with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        safe_blob_url(response.geturl())
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_DOWNLOAD_BYTES:
            raise ValueError(
                f"Image exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB "
                "download limit."
            )
        content = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError(
            f"Image exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB "
            "download limit."
        )

    from io import BytesIO

    with Image.open(BytesIO(content)) as source:
        original_size = source.size
        if original_size[0] * original_size[1] > MAX_SOURCE_PIXELS:
            raise ValueError(
                f"Image has {original_size[0] * original_size[1]:,} pixels; "
                f"limit is {MAX_SOURCE_PIXELS:,}."
            )
        if source.format in {"JPEG", "MPO"}:
            source.draft("RGB", (max_image_side, max_image_side))
        image = ImageOps.exif_transpose(source)
        image.thumbnail(
            (max_image_side, max_image_side),
            Image.Resampling.LANCZOS,
        )
        image.convert("RGB").save(destination, format="JPEG", quality=88)
    return original_size


def registered_models(
    client: MlflowClient,
    parameter_names: set[str],
) -> tuple[list[EvaluationModel], list[EvaluationModel]]:
    evaluatable: list[EvaluationModel] = []
    skipped: list[EvaluationModel] = []
    page_token = None

    while True:
        page = client.search_registered_models(
            max_results=100,
            page_token=page_token,
        )
        for registered_model in page:
            versions = registered_model.latest_versions or []
            if not versions:
                skipped.append(EvaluationModel(
                    name=registered_model.name,
                    version="",
                    run_id=None,
                    task="unknown",
                    family="unknown",
                    role="unknown",
                    parameter=None,
                    source_relative_path="",
                    status="SKIPPED",
                    skip_reason="No model version is available.",
                ))
                continue

            version = max(versions, key=lambda item: int(item.version))
            tags = {}
            if version.run_id:
                try:
                    tags = client.get_run(version.run_id).data.tags
                except Exception as error:
                    skipped.append(EvaluationModel(
                        name=registered_model.name,
                        version=str(version.version),
                        run_id=version.run_id,
                        task="unknown",
                        family="unknown",
                        role="unknown",
                        parameter=None,
                        source_relative_path="",
                        status="SKIPPED",
                        skip_reason=f"Cannot read source run metadata: {error}",
                    ))
                    continue

            source_path = tags.get("source_relative_path", "")
            model_label = checkpoint_parameter(source_path)
            parameter, reason = match_parameter(model_label, parameter_names)
            if not version.run_id:
                reason = "The model version has no source run ID."
            elif version.status != "READY":
                reason = f"Model version status is {version.status}, not READY."
            elif not source_path:
                reason = "The source run has no source_relative_path tag."
            elif model_label.casefold().startswith("all_"):
                reason = "Global model has no single matching ParameterName."
            elif parameter is None:
                reason = reason or "Model does not map to a CSV parameter."

            model = EvaluationModel(
                name=registered_model.name,
                version=str(version.version),
                run_id=version.run_id,
                task=tags.get("model_task", "unknown"),
                family=tags.get("model_family", "unknown"),
                role=tags.get("checkpoint_role", "unknown"),
                parameter=parameter,
                source_relative_path=source_path,
                status="READY" if reason is None else "SKIPPED",
                skip_reason=reason,
            )
            if reason is None:
                evaluatable.append(model)
            else:
                skipped.append(model)

        page_token = page.token
        if not page_token:
            break

    evaluatable.sort(key=lambda item: (item.parameter or "", item.name, item.version))
    skipped.sort(key=lambda item: (item.name, item.version))
    return evaluatable, skipped


def serializable_model(model: EvaluationModel) -> dict[str, Any]:
    return {
        "name": model.name,
        "version": model.version,
        "run_id": model.run_id,
        "task": model.task,
        "family": model.family,
        "role": model.role,
        "parameter": model.parameter,
        "source_relative_path": model.source_relative_path,
        "status": model.status,
        "skip_reason": model.skip_reason,
    }


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def write_csv_report(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def model_output_path(parts_dir: Path, model: EvaluationModel) -> Path:
    digest = hashlib.sha256(model.key.encode("utf-8")).hexdigest()[:20]
    return parts_dir / f"{digest}.jsonl.gz"


def write_prediction(
    output,
    model: EvaluationModel,
    row: dict[str, Any],
    row_number: int,
    image_url: str,
    dimensions: tuple[int, int] | None,
    predictions: Any = None,
    error: str | None = None,
) -> None:
    output.write(json.dumps({
        "model_name": model.name,
        "model_version": model.version,
        "model_task": model.task,
        "model_family": model.family,
        "checkpoint_role": model.role,
        "model_parameter": model.parameter,
        "csv_row_number": row_number,
        "record_id": row.get("`") or row.get("id"),
        "parameter_name": row.get("ParameterName"),
        "image_url": image_url,
        "original_image_size": dimensions,
        "predictions": predictions,
        "error": error,
    }, ensure_ascii=False) + "\n")


def predict_batch(
    model,
    registered_model: EvaluationModel,
    rows: list[tuple[int, dict[str, Any], str, tuple[int, int]]],
    output,
) -> tuple[int, int]:
    try:
        result = model.predict(pd.DataFrame({
            "image_path": [str(item[2]) for item in rows],
        }))
        if len(result) != len(rows):
            raise ValueError(
                f"Model returned {len(result)} predictions for {len(rows)} images."
            )
        for item, prediction in zip(rows, result["predictions_json"]):
            write_prediction(
                output,
                registered_model,
                item[1],
                item[0],
                item[1][IMAGE_COLUMN],
                item[3],
                predictions=json.loads(prediction),
            )
        return len(rows), 0
    except Exception as error:
        if len(rows) > 1:
            midpoint = len(rows) // 2
            first = predict_batch(model, registered_model, rows[:midpoint], output)
            second = predict_batch(model, registered_model, rows[midpoint:], output)
            return first[0] + second[0], first[1] + second[1]
        item = rows[0]
        write_prediction(
            output,
            registered_model,
            item[1],
            item[0],
            item[1][IMAGE_COLUMN],
            item[3],
            error=f"{type(error).__name__}: {error}",
        )
        return 0, 1


def make_model_summary(
    model: EvaluationModel,
    status: str,
    rows_total: int,
    predictions: int,
    errors: int,
    reason: str = "",
) -> dict[str, Any]:
    return {
        "model_name": model.name,
        "model_version": model.version,
        "model_task": model.task,
        "model_family": model.family,
        "checkpoint_role": model.role,
        "model_parameter": model.parameter or "",
        "source_relative_path": model.source_relative_path,
        "status": status,
        "rows_matched": rows_total,
        "predictions": predictions,
        "errors": errors,
        "reason": reason,
    }


def evaluate_model(
    client: MlflowClient,
    model_info: EvaluationModel,
    records: list[tuple[int, dict[str, Any]]],
    cache_dir: Path,
    part_path: Path,
    max_image_side: int,
    progress_callback,
) -> dict[str, Any]:
    prepared = []
    image_errors = {}
    image_cache: dict[str, tuple[Path, tuple[int, int]]] = {}

    for index, (row_number, row) in enumerate(records, start=1):
        image_url = (row.get(IMAGE_COLUMN) or "").strip()
        if not image_url or image_url.casefold() == "null":
            image_errors[row_number] = "ATR image URL is empty."
            if index % 128 == 0 or index == len(records):
                progress_callback("downloading", index, len(records))
            continue
        try:
            if image_url not in image_cache:
                safe_url = safe_blob_url(image_url)
                digest = hashlib.sha256(safe_url.encode("utf-8")).hexdigest()
                image_path = cache_dir / f"{digest}.jpg"
                dimensions = download_resized_image(
                    image_url,
                    image_path,
                    max_image_side,
                )
                image_cache[image_url] = (image_path, dimensions)
        except (OSError, ValueError, URLError, TimeoutError, MemoryError) as error:
            if isinstance(error, MemoryError):
                gc.collect()
            image_errors[row_number] = f"{type(error).__name__}: {error}"
            if index % 128 == 0 or index == len(records):
                progress_callback("downloading", index, len(records))
            continue
        image_path, dimensions = image_cache[image_url]
        prepared.append((row_number, row, image_path, dimensions))
        if index % 128 == 0 or index == len(records):
            progress_callback("downloading", index, len(records))

    total_predictions = 0
    total_errors = len(image_errors)
    try:
        model = mlflow.pyfunc.load_model(
            f"models:/{model_info.name}/{model_info.version}"
        )
        with gzip.open(part_path, "wt", encoding="utf-8") as output:
            for row_number, row in records:
                if row_number in image_errors:
                    write_prediction(
                        output,
                        model_info,
                        row,
                        row_number,
                        row.get(IMAGE_COLUMN, ""),
                        None,
                        error=image_errors[row_number],
                    )

            for start in range(0, len(prepared), INFERENCE_BATCH_SIZE):
                batch = prepared[start:start + INFERENCE_BATCH_SIZE]
                predictions, errors = predict_batch(
                    model,
                    model_info,
                    batch,
                    output,
                )
                total_predictions += predictions
                total_errors += errors
                completed = min(start + len(batch), len(prepared))
                progress_callback("predicting", completed, len(prepared))
        del model
        gc.collect()
    except Exception as error:
        if part_path.exists():
            part_path.unlink()
        with gzip.open(part_path, "wt", encoding="utf-8") as output:
            for row_number, row in records:
                write_prediction(
                    output,
                    model_info,
                    row,
                    row_number,
                    row.get(IMAGE_COLUMN, ""),
                    None,
                    error=f"Model evaluation failed: {type(error).__name__}: {error}",
                )
        return make_model_summary(
            model_info,
            "FAILED",
            len(records),
            0,
            len(records),
            f"{type(error).__name__}: {error}",
        )

    status = "COMPLETED" if total_errors == 0 else "COMPLETED_WITH_ERRORS"
    return make_model_summary(
        model_info,
        status,
        len(records),
        total_predictions,
        total_errors,
    )


def combine_prediction_parts(parts_dir: Path, output_path: Path) -> None:
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("wb") as combined:
        for part_path in sorted(parts_dir.glob("*.jsonl.gz")):
            with part_path.open("rb") as part:
                shutil.copyfileobj(part, combined)
    temporary_path.replace(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run each registered model only on ATR CSV rows with a matching "
            "ParameterName."
        )
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-image-side", type=int, default=1024)
    parser.add_argument(
        "--max-models",
        type=int,
        help="Limit model count for a small smoke test.",
    )
    parser.add_argument(
        "--max-rows-per-model",
        type=int,
        help="Limit rows for a small smoke test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_image_side < 32:
        raise SystemExit("--max-image-side must be at least 32 pixels.")
    if args.max_models is not None and args.max_models < 1:
        raise SystemExit("--max-models must be positive.")
    if args.max_rows_per_model is not None and args.max_rows_per_model < 1:
        raise SystemExit("--max-rows-per-model must be positive.")

    csv_path = args.csv.resolve()
    rows = read_csv_rows(csv_path)
    if not rows:
        raise SystemExit(f"No CSV records found in {csv_path}.")
    if any(IMAGE_COLUMN not in row for row in rows):
        raise SystemExit(f"CSV must include an {IMAGE_COLUMN!r} column.")

    rows_by_parameter: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for row_number, row in enumerate(rows, start=2):
        parameter = (row.get("ParameterName") or "").strip()
        if parameter:
            rows_by_parameter[parameter].append((row_number, row))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = args.output_dir / "prediction_parts"
    parts_dir.mkdir(exist_ok=True)
    progress_path = args.output_dir / "progress.json"
    summary_path = args.output_dir / "model_summary.csv"
    skipped_path = args.output_dir / "skipped_models.csv"
    predictions_path = args.output_dir / "predictions.jsonl.gz"

    input_stat = csv_path.stat()
    expected_metadata = {
        "tracking_uri": args.tracking_uri,
        "csv_path": str(csv_path),
        "csv_size": input_stat.st_size,
        "csv_mtime_ns": input_stat.st_mtime_ns,
        "max_image_side": args.max_image_side,
        "max_models": args.max_models,
        "max_rows_per_model": args.max_rows_per_model,
    }
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        for key, value in expected_metadata.items():
            if progress.get(key) != value:
                raise SystemExit(
                    f"Existing progress file uses different {key}. "
                    "Choose another --output-dir for a new evaluation."
                )
    else:
        progress = {
            **expected_metadata,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed": {},
            "skipped": [],
            "active_model": None,
        }
    if progress.get("finished_at") and predictions_path.is_file():
        print(f"Evaluation already complete: {predictions_path.resolve()}")
        return

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    models, skipped = registered_models(client, set(rows_by_parameter))
    if args.max_models is not None:
        models = models[:args.max_models]
    if args.max_rows_per_model is not None:
        rows_by_parameter = {
            parameter: records[:args.max_rows_per_model]
            for parameter, records in rows_by_parameter.items()
        }
    progress["skipped"] = [serializable_model(model) for model in skipped]

    summary = list(progress["completed"].values())
    skipped_rows = [
        make_model_summary(
            model,
            "SKIPPED",
            0,
            0,
            0,
            model.skip_reason or "",
        )
        for model in skipped
    ]
    write_csv_report(
        skipped_path,
        skipped_rows,
        [
            "model_name", "model_version", "model_task", "model_family",
            "checkpoint_role", "model_parameter", "source_relative_path",
            "status", "rows_matched", "predictions", "errors", "reason",
        ],
    )

    completed_models = progress["completed"]
    total_models = len(models)
    for index, model_info in enumerate(models, start=1):
        if model_info.key in completed_models:
            continue
        records = rows_by_parameter.get(model_info.parameter or "", [])
        if args.max_rows_per_model is not None:
            records = records[:args.max_rows_per_model]

        if not records:
            result = make_model_summary(
                model_info,
                "SKIPPED",
                0,
                0,
                0,
                "No CSV rows match this model parameter.",
            )
            completed_models[model_info.key] = result
            atomic_write_json(progress_path, progress)
            continue

        part_path = model_output_path(parts_dir, model_info)
        if part_path.exists():
            part_path.unlink()
        progress["active_model"] = {
            **serializable_model(model_info),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "stage": "downloading",
            "rows_total": len(records),
            "rows_processed": 0,
        }
        atomic_write_json(progress_path, progress)

        def update_active(stage: str, processed: int, total: int) -> None:
            progress["active_model"]["stage"] = stage
            progress["active_model"]["rows_processed"] = processed
            progress["active_model"]["rows_total"] = total
            if processed == total or processed % 128 == 0:
                atomic_write_json(progress_path, progress)

        print(
            f"[{index}/{total_models}] {model_info.role} "
            f"{model_info.parameter}: {model_info.name} "
            f"({len(records)} rows)",
            flush=True,
        )
        with tempfile.TemporaryDirectory(
            prefix="mlflow_atr_images_",
            dir=args.output_dir,
        ) as cache:
            result = evaluate_model(
                client,
                model_info,
                records,
                Path(cache),
                part_path,
                args.max_image_side,
                update_active,
            )

        completed_models[model_info.key] = result
        progress["active_model"] = None
        progress["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(progress_path, progress)
        summary = list(completed_models.values())
        summary.extend(skipped_rows)
        write_csv_report(
            summary_path,
            summary,
            [
                "model_name", "model_version", "model_task", "model_family",
                "checkpoint_role", "model_parameter", "source_relative_path",
                "status", "rows_matched", "predictions", "errors", "reason",
            ],
        )

    if len(completed_models) == total_models:
        combine_prediction_parts(parts_dir, predictions_path)
        progress["finished_at"] = datetime.now(timezone.utc).isoformat()
        progress["active_model"] = None
        atomic_write_json(progress_path, progress)
        shutil.rmtree(parts_dir)
        summary = list(completed_models.values())
        summary.extend(skipped_rows)
        write_csv_report(
            summary_path,
            summary,
            [
                "model_name", "model_version", "model_task", "model_family",
                "checkpoint_role", "model_parameter", "source_relative_path",
                "status", "rows_matched", "predictions", "errors", "reason",
            ],
        )
    print(f"Evaluation output: {args.output_dir.resolve()}")
    print(f"Models mapped to CSV parameters: {len(models)}")
    print(f"Models skipped: {len(skipped)}")


if __name__ == "__main__":
    main()
