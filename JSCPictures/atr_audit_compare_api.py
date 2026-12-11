"""API and small browser UI for filtering ATR/audit photo comparisons.

Run from the repository root:
    uvicorn JSCPictures.atr_audit_compare_api:app --host 127.0.0.1 --port 8010

Optional environment variables:
    ATR_CSV_PATH       Path to ATR_csv.csv (defaults beside this file)
    RATINGS_CSV_PATH   CSV with image filename + rating columns
    RATING_MASTER_PATH Positive/Negative master CSV (defaults beside this file)
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse


HERE = Path(__file__).resolve().parent
ATR_CSV = Path(os.environ.get("ATR_CSV_PATH", HERE / "ATR_csv.csv"))
RATINGS_CSV = os.environ.get("RATINGS_CSV_PATH", "")
RATING_MASTER_CSV = Path(os.environ.get("RATING_MASTER_PATH", HERE / "PositiveNegativeRanking.csv"))
CLASSIFIER_SCRIPT = HERE / "jsc_audit_classify_predict_from_pt_list.py"
PARAMETER_PREDICTION_SCRIPT = HERE / "server_predict_segementation_parameter_resnet_ranking.py"
PARAMETER_RANKING_SCRIPT = HERE / "jsc_audit_classify_predict_from_pt_list.py"
PARAMETER_RANKING_MASTER_CSV = (
    Path(os.environ.get(
        "PARAMETER_RANKING_MASTER_PATH",
        HERE / "JSCPictures" / "sorted_by_jsc" / "yolo_predictions" / "PositiveNegativeRanking.csv",
    ))
)
PT_LIST_CSV = os.environ.get("PT_LIST_CSV", str(HERE / "pt_files_list_run_model.csv"))
CLASSIFIER_LOG_DIR = HERE / "atr_classifier_logs"
PREDICTION_TIMEOUT_SECONDS = 6 * 60 * 60
PREDICTION_LOCK = threading.Lock()
app = FastAPI(title="ATR Audit Comparison API", version="1.0.0")
ACTIVE_RECORDS: list[dict[str, str]] | None = None
ACTIVE_RATINGS: dict[str, dict[str, str]] | None = None


def clean(value: Any) -> str:
    value = "" if value is None else str(value).strip()
    return "" if value.upper() in {"NULL", "NAN"} else value


def image_name(url: str) -> str:
    return unquote(Path(urlparse(url).path).name).lower()


def load_records() -> list[dict[str, str]]:
    if ACTIVE_RECORDS is not None:
        return ACTIVE_RECORDS
    if not ATR_CSV.exists():
        raise HTTPException(500, f"ATR CSV not found: {ATR_CSV}")
    content = ATR_CSV.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise HTTPException(500, "ATR CSV has no header")
    required = {"JSCName", "DomainName", "ParameterName", "AuditMonth", "AuditCycle"}
    missing = required.difference(reader.fieldnames)
    if missing:
        raise HTTPException(500, "ATR CSV missing columns: " + ", ".join(sorted(missing)))
    result = []
    for index, row in enumerate(reader):
        # ATR_csv.csv's first column is intentionally unnamed; preserve its value as the record ID.
        record_id = clean(row.get("", "")) or clean(row.get("Unnamed: 0", "")) or str(index + 1)
        result.append({key: clean(value) for key, value in row.items()} | {"RecordId": record_id})
    return result


@app.post("/api/load-atr-csv")
async def load_atr_csv(file: UploadFile = File(...)):
    """Load a user-selected ATR CSV as the active source for filters and comparisons."""
    global ACTIVE_RECORDS
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Select an ATR .csv file")
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(413, "ATR CSV must be 50 MB or smaller")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "CSV must be UTF-8 or Windows-1252 encoded") from exc
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise HTTPException(400, "CSV has no header row")
    required = {"JSCName", "DomainName", "ParameterName", "AuditMonth", "AuditCycle"}
    missing = required.difference(reader.fieldnames)
    if missing:
        raise HTTPException(400, "CSV is missing columns: " + ", ".join(sorted(missing)))
    records = []
    for index, row in enumerate(reader):
        record_id = clean(row.get("", "")) or clean(row.get("Unnamed: 0", "")) or str(index + 1)
        records.append({key: clean(value) for key, value in row.items()} | {"RecordId": record_id})
    ACTIVE_RECORDS = records
    return {"filename": Path(file.filename).name, "records_loaded": len(records)}


@lru_cache(maxsize=1)
def load_ratings() -> dict[str, dict[str, str]]:
    if ACTIVE_RATINGS is not None:
        return ACTIVE_RATINGS
    if not RATINGS_CSV:
        # Keep prior per-JSC classifier runs available after an API restart.
        merged: dict[str, dict[str, str]] = {}
        if CLASSIFIER_LOG_DIR.exists():
            for path in sorted(CLASSIFIER_LOG_DIR.glob("*_atr_classifications.csv")):
                content = path.read_bytes()
                try:
                    text = content.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = content.decode("cp1252")
                merged.update(parse_ratings(text))
        return merged
    path = Path(RATINGS_CSV)
    if not path.exists():
        return {}
    content = path.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")
    return parse_ratings(text)


def parse_ratings(text: str) -> dict[str, dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        return {}
    name_col = next((c for c in reader.fieldnames if c.lower() in {
        "filename", "bloburl", "imageurl", "image_url", "file", "path"
    }), None)
    if not name_col:
        return {}
    ratings = {}
    for row in reader:
        name = image_name(clean(row.get(name_col, "")))
        if name:
            ratings[name] = row
            # ATR blob names often have no extension while temporary classifier inputs do.
            ratings.setdefault(Path(name).stem.lower(), row)
    return ratings


@lru_cache(maxsize=4)
def load_rating_master(path: Path | None = None) -> dict[str, dict[str, Any]]:
    typed: dict[str, set[str]] = {}
    qualities: dict[str, set[float]] = {}
    master_path = path or RATING_MASTER_CSV
    if not master_path.exists():
        return {}
    content = master_path.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    for row in reader:
        raw_param = clean(row.get("Parameter_Name", ""))
        param = "" if raw_param.upper() in {"NULL", "NAN"} else normalize(raw_param)
        obs = clean(row.get("Observation_Type", "")).title()
        if obs not in {"Positive", "Negative", "Neutral"}:
            continue
        try:
            quality = float(clean(row.get("Normalized_scoring", "")))
        except (TypeError, ValueError):
            quality = None
        for candidate in {clean(row.get("Rating_Name", "")), clean(row.get("Customized_Name", ""))} - {""}:
            key = normalize(candidate)
            map_key = f"{param}|{key}"
            typed.setdefault(map_key, set()).add(obs)
            if quality is not None:
                qualities.setdefault(map_key, set()).add(quality)
    return {
        key: {
            "type": next(iter(types)) if len(types) == 1 else "Ambiguous",
            "quality": next(iter(qualities[key])) if len(qualities.get(key, set())) == 1 else None,
        }
        for key, types in typed.items()
    }


def normalize(value: Any) -> str:
    return "".join(ch for ch in clean(value).lower().replace("&", "and") if ch.isalnum())


def classify_rating(parameter: str, rating: str, master_path: Path | None = None) -> str:
    if not rating:
        return "not_rated"
    master = load_rating_master(master_path)
    key = normalize(rating)
    match = master.get(f"{normalize(parameter)}|{key}") or master.get(f"|{key}")
    if not match:
        return "not_in_master"
    if match["type"] == "Ambiguous":
        return "ambiguous"
    return match["type"].lower()


def rating_details(parameter: str, rating: str) -> dict[str, Any]:
    if not rating:
        return {}
    master = load_rating_master()
    key = normalize(rating)
    return master.get(f"{normalize(parameter)}|{key}") or master.get(f"|{key}") or {}


def number_or_none(value: Any) -> float | None:
    try:
        return float(clean(value).replace("%", ""))
    except (TypeError, ValueError):
        return None


def recommendation_period(month: str, cycle: str) -> int:
    month_match = re.search(r"([A-Za-z]{3,})[- /']+(\d{2,4})", month)
    if month_match:
        month_num = {name: i for i, name in enumerate(
            ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
        )}.get(month_match.group(1)[:3].lower(), 0)
        year = int(month_match.group(2))
        if year < 100:
            year += 2000
    else:
        iso_match = re.search(r"(\d{4})[-/](\d{1,2})", month)
        year, month_num = (int(iso_match.group(1)), int(iso_match.group(2))) if iso_match else (0, 0)
    cycle_match = re.search(r"\d+", cycle or "")
    cycle_num = int(cycle_match.group()) if cycle_match else 0
    return (year * 12 + month_num) * 100 + cycle_num


def image_signature_matches(suffix: str, content: bytes) -> bool:
    if suffix in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    if suffix == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix == ".webp":
        return len(content) >= 12 and content.startswith(b"RIFF") and content[8:12] == b"WEBP"
    return False


def _safe_path_part(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean(value)).strip(" .") or "unknown"


def _run_checked_script(
    command: list[str], env: dict[str, str], label: str
) -> subprocess.CompletedProcess:
    try:
        completed = subprocess.run(
            command, cwd=str(HERE), env=env, capture_output=True, text=True,
            check=False, timeout=PREDICTION_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, f"{label} exceeded the six-hour API time limit") from exc
    except OSError as exc:
        raise HTTPException(500, f"Could not start {label}: {exc}") from exc
    if completed.returncode != 0:
        output = (completed.stderr or completed.stdout or f"{label} failed").strip()
        raise HTTPException(500, f"{label} failed: {'; '.join(output.splitlines()[-8:])}"[:2000])
    return completed


def _run_parameter_and_ranking_scripts(
    image_path: Path,
    image_root: Path,
    output_root: Path,
    jsc: str,
    domain: str,
    parameter: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not PARAMETER_PREDICTION_SCRIPT.is_file():
        raise HTTPException(500, "Parameter prediction script is not installed")
    if not PARAMETER_RANKING_SCRIPT.is_file():
        raise HTTPException(500, "Ranking prediction script is not installed")
    if not Path(PT_LIST_CSV).is_file():
        raise HTTPException(500, "Ranking model list is not installed")
    if not PARAMETER_RANKING_MASTER_CSV.is_file():
        raise HTTPException(500, "Positive/negative ranking map is not installed")

    safe_jsc = _safe_path_part(jsc)
    prediction_env = os.environ.copy()
    prediction_env["PARAMETER_ACTIVE_CSV"] = os.environ.get(
        "PARAMETER_ACTIVE_CSV", r"D:\SeptemberPictures\parameteractive (1)_csv.csv"
    )
    ranking_env = os.environ.copy()
    ranking_env.update({
        "PT_LIST_CSV": str(PT_LIST_CSV),
        "IMAGE_DIR": str(image_root),
        "OUTPUT_ROOT": str(output_root),
        "JSC_FILTER": safe_jsc,
    })

    with PREDICTION_LOCK:
        parameter_process = _run_checked_script(
            [
                sys.executable, str(PARAMETER_PREDICTION_SCRIPT),
                "--portal-predict", "--image-path", str(image_path), "--domain", domain,
            ],
            prediction_env,
            "Parameter prediction",
        )
        marker = "PORTAL_PREDICTION_JSON:"
        payload = next(
            (line[len(marker):] for line in reversed(parameter_process.stdout.splitlines())
             if line.startswith(marker)),
            None,
        )
        if payload is None:
            raise HTTPException(502, "Parameter prediction script returned no structured prediction")
        try:
            parameter_predictions = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise HTTPException(502, "Parameter prediction script returned invalid JSON") from exc
        if (not isinstance(parameter_predictions, list)
                or any(not isinstance(item, dict) for item in parameter_predictions)):
            raise HTTPException(502, "Parameter prediction script returned an invalid result")
        if not parameter_predictions:
            raise HTTPException(422, "Parameter prediction did not identify a parameter")

        _run_checked_script(
            [sys.executable, str(PARAMETER_RANKING_SCRIPT)],
            ranking_env,
            "Ranking prediction",
        )

    output_csv = output_root / "audit_all_yolo_predictions.csv"
    if not output_csv.is_file() or output_csv.stat().st_size == 0:
        raise HTTPException(422, "Ranking prediction did not produce an output CSV")
    try:
        with output_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except UnicodeDecodeError:
        with output_csv.open("r", encoding="cp1252", newline="") as stream:
            rows = list(csv.DictReader(stream))

    wanted_parameter = normalize(parameter)
    wanted_filename = image_path.name.casefold()
    ranking_predictions = []
    for row in rows:
        model_name = re.sub(r"_model$", "", clean(row.get("Parameter", "")), flags=re.I)
        if (row.get("FileName", "").casefold() != wanted_filename
                or normalize(model_name) != wanted_parameter):
            continue
        rating = clean(row.get("PredictedClass", ""))
        status = classify_rating(parameter, rating, PARAMETER_RANKING_MASTER_CSV)
        try:
            confidence = float(clean(row.get("Confidence", "")))
        except ValueError:
            confidence = None
        ranking_predictions.append({
            "model": clean(row.get("Parameter", "")),
            "rating": rating,
            "confidence": confidence,
            "status": status,
            "is_positive": status == "positive",
            "is_negative": status == "negative",
        })
    if not ranking_predictions:
        raise HTTPException(422, f"No ranking prediction was produced for parameter {parameter!r}")
    return parameter_predictions, ranking_predictions


def with_photos(row: dict[str, str]) -> dict[str, Any]:
    ratings = load_ratings()
    result: dict[str, Any] = {
        "record_id": row["RecordId"],
        "jsc": row.get("JSCName", ""),
        "domain": row.get("DomainName", ""),
        "parameter": row.get("ParameterName", ""),
        "zone": row.get("Zone", ""),
        "audit_month": row.get("AuditMonth", ""),
        "audit_cycle": row.get("AuditCycle", ""),
        "audit_photos": [],
        "atr_photos": [],
    }
    for kind, prefix in (("audit", "audit_photo"), ("atr", "atr_photo")):
        for slot in range(1, 4):
            url = row.get(f"{prefix}{slot}", "")
            if url:
                rating = ratings.get(image_name(url), {})
                photo = {
                    "slot": slot,
                    "url": url,
                    "filename": image_name(url),
                    "rating": rating.get("PredictedClass", rating.get("Rating_Name", rating.get("rating", ""))),
                    "confidence": rating.get("Confidence", rating.get("confidence", "")),
                }
                photo["status"] = classify_rating(result["parameter"], photo["rating"])
                photo["is_positive"] = photo["status"] == "positive"
                photo["quality"] = rating_details(result["parameter"], photo["rating"]).get("quality")
                result[f"{kind}_photos"].append(photo)
    status_order = ("positive", "negative", "neutral", "ambiguous", "not_in_master", "not_rated")
    for kind in ("audit", "atr"):
        statuses = {photo["status"] for photo in result[f"{kind}_photos"]}
        result[f"{kind}_status"] = next((status for status in status_order if status in statuses), "not_rated")
    return result


@app.post("/api/load-ratings-csv")
async def load_ratings_csv(file: UploadFile = File(...)):
    global ACTIVE_RATINGS
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Select a ratings .csv file")
    content = await file.read()
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(413, "Ratings CSV must be 100 MB or smaller")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "CSV must be UTF-8 or Windows-1252 encoded") from exc
    ratings = parse_ratings(text)
    if not ratings:
        raise HTTPException(400, "Ratings CSV needs an image filename column such as FileName or BlobURL")
    current = dict(load_ratings())
    current.update(ratings)
    ACTIVE_RATINGS = current
    load_ratings.cache_clear()
    return {"filename": Path(file.filename).name, "pictures_with_ratings": len(ratings)}


@app.post("/api/run-audit-classifier")
def run_audit_classifier(jsc: str = Query(..., min_length=1)):
    """Download and classify ATR photos for one selected JSC using the existing classifier script."""
    global ACTIVE_RATINGS
    if not CLASSIFIER_SCRIPT.exists():
        raise HTTPException(500, f"Classifier script not found: {CLASSIFIER_SCRIPT}")
    wanted = jsc.casefold()
    records = [r for r in load_records() if r.get("JSCName", "").casefold() == wanted]
    if not records:
        raise HTTPException(404, f"No ATR records found for JSC: {jsc}")

    def safe_part(value: str) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .") or "unknown"

    with tempfile.TemporaryDirectory(prefix="atr_jsc_classify_") as temp_name:
        temp = Path(temp_name)
        image_root, output_root = temp / "images", temp / "output"
        image_root.mkdir()
        seen: set[str] = set()
        downloaded = skipped = 0
        skip_reasons: dict[str, int] = {}

        def skip(reason: str) -> None:
            nonlocal skipped
            skipped += 1
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

        allowed_host = os.environ.get("ATR_IMAGE_HOST_SUFFIX", ".blob.core.windows.net").lower()
        for row in records:
            for slot in range(1, 4):
                url = row.get(f"atr_photo{slot}", "")
                if not url:
                    continue
                parsed = urlparse(url)
                if parsed.scheme != "https" or not (parsed.hostname or "").lower().endswith(allowed_host):
                    skip("URL is not HTTPS on the configured blob host")
                    continue
                name = image_name(url)
                if name in seen:
                    continue
                seen.add(name)
                try:
                    # ATR URLs commonly contain literal spaces in cycle/folder names.
                    request = Request(quote(url, safe=":/?&=%+#"), headers={"User-Agent": "ATR-Audit-Compare/1.0"})
                    with urlopen(request, timeout=30) as response:
                        content_type = response.headers.get_content_type().lower()
                        data = response.read(25 * 1024 * 1024 + 1)
                    if len(data) > 25 * 1024 * 1024:
                        skip("image exceeds 25 MB")
                        continue
                    # Some ATR blob URLs have no extension and are served as octet-stream;
                    # inspect the file signature so those images still get classified.
                    if data.startswith(b"\xff\xd8\xff"):
                        suffix = ".jpg"
                    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
                        suffix = ".png"
                    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
                        suffix = ".webp"
                    else:
                        suffix = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(content_type)
                    if not suffix:
                        skip(f"unsupported content type or image format: {content_type}")
                        continue
                    domain_dir = safe_part(row.get("DomainName", ""))
                    param_dir = safe_part(row.get("ParameterName", ""))
                    target_dir = image_root / safe_part(jsc) / domain_dir / param_dir
                    target_dir.mkdir(parents=True, exist_ok=True)
                    stem = safe_part(Path(name).stem)
                    (target_dir / f"{stem}{suffix}").write_bytes(data)
                    downloaded += 1
                except Exception:
                    skip("download failed; check blob access and URL availability")

        if not downloaded:
            reasons = "; ".join(f"{reason}: {count}" for reason, count in skip_reasons.items())
            raise HTTPException(400, f"No classifiable ATR images downloaded for {jsc}; skipped {skipped}. {reasons}")

        output_root.mkdir()
        process_env = os.environ.copy()
        process_env.update({
            "IMAGE_DIR": str(image_root),
            "OUTPUT_ROOT": str(output_root),
            "PT_LIST_CSV": PT_LIST_CSV,
            "JSC_FILTER": jsc,
        })
        try:
            completed = subprocess.run(
                [sys.executable, str(CLASSIFIER_SCRIPT)], cwd=str(HERE.parent), env=process_env,
                capture_output=True, text=True, check=False, timeout=6 * 60 * 60,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "ATR classifier exceeded the 6-hour API limit") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "Classifier failed").strip().splitlines()[-12:]
            raise HTTPException(500, "Classifier failed:\n" + "\n".join(detail))
        output_csv = output_root / "audit_all_yolo_predictions.csv"
        if not output_csv.exists():
            raise HTTPException(500, "Classifier finished but did not write its prediction CSV")
        if not output_csv.stat().st_size:
            raise HTTPException(500, "Classifier output CSV is empty")
        CLASSIFIER_LOG_DIR.mkdir(parents=True, exist_ok=True)
        jsc_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", jsc).strip("_")[:70] or "jsc"
        log_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{jsc_slug}_atr_classifications.csv"
        log_path = CLASSIFIER_LOG_DIR / log_name
        shutil.copyfile(output_csv, log_path)
        content = output_csv.read_bytes()
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("cp1252")
        ratings = parse_ratings(text)
        if not ratings:
            raise HTTPException(500, "Classifier output contained no prediction rows")

    ACTIVE_RATINGS = ratings
    load_ratings.cache_clear()
    return {
        "script": CLASSIFIER_SCRIPT.name,
        "jsc": jsc,
        "atr_images_downloaded": downloaded,
        "images_skipped": skipped,
        "skip_reasons": skip_reasons,
        "pictures_with_ratings": len(ratings),
        "log_file": log_name,
        "message": "Predictions were generated from this JSC's ATR photos.",
    }


@app.get("/api/classifier-logs/{filename}")
def download_classifier_log(filename: str):
    """Download a saved per-JSC prediction CSV from a classifier run."""
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith("_atr_classifications.csv"):
        raise HTTPException(400, "Invalid classifier log filename")
    path = CLASSIFIER_LOG_DIR / safe_name
    if not path.is_file():
        raise HTTPException(404, "Classifier log not found")
    return FileResponse(path, media_type="text/csv", filename=safe_name)


@app.get("/api/filters")
def filters(jsc: str | None = None, domain: str | None = None):
    rows = load_records()
    all_jscs = sorted({r.get("JSCName", "") for r in rows if r.get("JSCName")})
    if jsc:
        rows = [r for r in rows if r.get("JSCName", "").casefold() == jsc.casefold()]
    if domain:
        rows = [r for r in rows if r.get("DomainName", "").casefold() == domain.casefold()]
    return {
        # Keep the JSC dropdown complete even while domain/parameter options are narrowed.
        "jscs": all_jscs,
        "domains": sorted({r.get("DomainName", "") for r in rows if r.get("DomainName")}),
        "parameters": sorted({r.get("ParameterName", "") for r in rows if r.get("ParameterName")}),
        "audit_cycles": sorted({r.get("AuditCycle", "") for r in rows if r.get("AuditCycle")}),
    }


@app.get("/api/atr-audit-comparison")
def comparisons(
    jsc: str = Query(..., min_length=1),
    domain: str = Query(..., min_length=1),
    parameter: str = Query(..., min_length=1),
    audit_cycle: str | None = None,
    zone: str | None = None,
):
    rows = load_records()
    selected = [r for r in rows if r.get("JSCName", "").casefold() == jsc.casefold()
                and r.get("DomainName", "").casefold() == domain.casefold()
                and r.get("ParameterName", "").casefold() == parameter.casefold()
                and (not audit_cycle or r.get("AuditCycle", "").casefold() == audit_cycle.casefold())
                and (not zone or r.get("Zone", "").casefold() == zone.casefold())]
    items = [with_photos(r) for r in selected]
    candidates = []
    seen = set()
    for item in items:
        for photo in item["atr_photos"]:
            filename = photo.get("filename", "").casefold()
            if not filename or filename in seen:
                continue
            seen.add(filename)
            candidates.append({
                "jsc": item["jsc"], "domain": item["domain"], "parameter": item["parameter"],
                "zone": item["zone"], "record_id": item["record_id"],
                "audit_month": item["audit_month"], "audit_cycle": item["audit_cycle"],
                "photo": photo,
            })
    status_order = {"positive": 0, "neutral": 1, "ambiguous": 2, "not_in_master": 2, "not_rated": 2, "negative": 3}
    candidates.sort(key=lambda c: (
        status_order.get(c["photo"].get("status", "not_rated"), 2),
        -(number_or_none(c["photo"].get("quality")) if number_or_none(c["photo"].get("quality")) is not None else -1),
        -(number_or_none(c["photo"].get("confidence")) if number_or_none(c["photo"].get("confidence")) is not None else -1),
        -recommendation_period(c["audit_month"], c["audit_cycle"]),
        c["photo"].get("filename", "").casefold(),
    ))
    positives = [c for c in candidates if c["photo"].get("status") == "positive"]
    recommendations = (positives or candidates)[:3]
    return {
        "count": len(items), "items": items,
        "positive_candidates_found": len(positives),
        "top_3_recommendations": recommendations,
    }


@app.post("/api/predict-picture-parameter-ranking")
async def predict_picture_parameter_ranking(
    jsc: str = Form(..., min_length=1, max_length=200),
    domain: str = Form(..., min_length=1, max_length=200),
    param: str = Form(..., min_length=1, max_length=200),
    picture: UploadFile = File(...),
):
    """Predict an image parameter, predict its ranking, and map it to positive/negative."""
    if not picture.filename:
        raise HTTPException(400, "Select a picture to classify")
    suffix = Path(picture.filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "Picture must be a JPEG, PNG, or WebP image")
    content = await picture.read(25 * 1024 * 1024 + 1)
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(413, "Picture must be 25 MB or smaller")
    if not image_signature_matches(suffix, content):
        raise HTTPException(400, "Picture content does not match its JPEG, PNG, or WebP filename")
    try:
        from PIL import Image, UnidentifiedImageError

        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Uploaded picture is not a valid supported image") from exc

    safe_filename = _safe_path_part(Path(picture.filename).stem) + suffix
    with tempfile.TemporaryDirectory(prefix="atr_parameter_ranking_") as temp_name:
        temp_root = Path(temp_name)
        image_root = temp_root / "images"
        image_path = (
            image_root / _safe_path_part(jsc) / _safe_path_part(domain)
            / _safe_path_part(param) / safe_filename
        )
        image_path.parent.mkdir(parents=True)
        image_path.write_bytes(content)
        output_root = temp_root / "output"
        output_root.mkdir()
        parameter_predictions, ranking_predictions = await asyncio.to_thread(
            _run_parameter_and_ranking_scripts,
            image_path, image_root, output_root, jsc, domain, param,
        )

    top_parameter = parameter_predictions[0] if parameter_predictions else None
    return {
        "jsc": clean(jsc),
        "domain": clean(domain),
        "requested_parameter": clean(param),
        "picture": safe_filename,
        "predicted_parameter": top_parameter.get("parameter") if top_parameter else None,
        "parameter_matches_requested": (
            normalize(top_parameter.get("parameter", "")) == normalize(param)
            if top_parameter else False
        ),
        "parameter_predictions": parameter_predictions,
        "ranking_predictions": ranking_predictions,
        "ranking_status": ranking_predictions[0]["status"],
        "is_positive": any(item["is_positive"] for item in ranking_predictions),
        "is_negative": any(item["is_negative"] for item in ranking_predictions),
    }


@app.post("/api/classify-picture")
async def classify_picture(
    jsc: str = Query(..., min_length=1),
    domain: str = Query(..., min_length=1),
    parameter: str = Query(..., min_length=1),
    picture: UploadFile = File(...),
):
    """Classify an uploaded picture and return linked audit/ATR photo statuses."""
    if not CLASSIFIER_SCRIPT.is_file():
        raise HTTPException(500, f"Classifier script not found: {CLASSIFIER_SCRIPT}")
    if not picture.filename:
        raise HTTPException(400, "Select a picture to classify")
    suffix = Path(picture.filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "Picture must be a JPEG, PNG, or WebP image")

    content = await picture.read(25 * 1024 * 1024 + 1)
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(413, "Picture must be 25 MB or smaller")
    if not image_signature_matches(suffix, content):
        raise HTTPException(400, "Picture content does not match its JPEG, PNG, or WebP filename")

    selected = [
        row for row in load_records()
        if row.get("JSCName", "").casefold() == jsc.casefold()
        and row.get("DomainName", "").casefold() == domain.casefold()
        and row.get("ParameterName", "").casefold() == parameter.casefold()
    ]
    if not selected:
        raise HTTPException(404, "No ATR records found for the selected JSC, domain, and parameter")

    def safe_part(value: str) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .") or "unknown"

    with tempfile.TemporaryDirectory(prefix="atr_picture_classify_") as temp_name:
        temp = Path(temp_name)
        image_root = temp / "images"
        output_root = temp / "output"
        target_dir = image_root / safe_part(jsc) / safe_part(domain) / safe_part(parameter)
        target_dir.mkdir(parents=True)
        filename = safe_part(Path(picture.filename).stem) + suffix
        (target_dir / filename).write_bytes(content)
        output_root.mkdir()

        process_env = os.environ.copy()
        process_env.update({
            "IMAGE_DIR": str(image_root),
            "OUTPUT_ROOT": str(output_root),
            "PT_LIST_CSV": PT_LIST_CSV,
            "JSC_FILTER": jsc,
        })
        try:
            completed = subprocess.run(
                [sys.executable, str(CLASSIFIER_SCRIPT)], cwd=str(HERE.parent), env=process_env,
                capture_output=True, text=True, check=False, timeout=6 * 60 * 60,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "Picture classifier exceeded the 6-hour API limit") from exc
        except OSError as exc:
            raise HTTPException(500, f"Could not start picture classifier: {exc}") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "Classifier failed").strip().splitlines()[-12:]
            raise HTTPException(500, "Classifier failed:\n" + "\n".join(detail))

        output_csv = output_root / "audit_all_yolo_predictions.csv"
        if not output_csv.is_file() or not output_csv.stat().st_size:
            raise HTTPException(422, "No prediction was generated; check that a classifier model matches the selected parameter")
        try:
            with output_csv.open("r", encoding="utf-8-sig", newline="") as stream:
                predictions = list(csv.DictReader(stream))
        except UnicodeDecodeError:
            with output_csv.open("r", encoding="cp1252", newline="") as stream:
                predictions = list(csv.DictReader(stream))
        if not predictions:
            raise HTTPException(422, "No prediction was generated; check that a classifier model matches the selected parameter")

    prediction_results = []
    for prediction in predictions:
        rating = clean(prediction.get("PredictedClass", ""))
        status = classify_rating(parameter, rating)
        prediction_results.append({
            "model": clean(prediction.get("Parameter", "")),
            "rating": rating,
            "confidence": clean(prediction.get("Confidence", "")),
            "status": status,
            "is_positive": status == "positive",
        })
    items = [with_photos(row) for row in selected]
    return {
        "jsc": jsc,
        "domain": domain,
        "parameter": parameter,
        "picture": filename,
        "is_positive": any(prediction["is_positive"] for prediction in prediction_results),
        "predictions": prediction_results,
        "count": len(items),
        "items": items,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(PAGE)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATR Audit Comparison</title><style>
body{font:14px system-ui,sans-serif;margin:0;background:#f4f6fa;color:#182235}header{background:#17233b;color:white;padding:18px 4vw}main{max-width:1200px;margin:auto;padding:18px}section,.item{background:white;border:1px solid #e1e6ef;border-radius:10px;padding:14px;margin-bottom:14px}.filters{display:flex;gap:10px;flex-wrap:wrap}label{display:grid;gap:4px;color:#667085;font-size:12px}select,button{padding:9px;border:1px solid #ccd4e0;border-radius:6px;background:white;font:inherit}button{background:#3569d4;color:white;border:0;cursor:pointer}.item h3{margin:0 0 10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.photo img{width:100%;height:250px;object-fit:contain;background:#edf0f5}.photo div{font-size:12px;color:#586579;margin:5px 0}.muted{color:#667085}.status{display:inline-block;padding:2px 8px;border-radius:99px;font-weight:600}.positive{background:#e4f6eb;color:#137543}.negative{background:#fee8e7;color:#b42318}.neutral,.ambiguous,.unknown{background:#fff2d6;color:#8b5b00}.recommendations{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}.recommendation{border:1px solid #e1e6ef;border-radius:8px;padding:10px}.recommendation img{width:100%;height:190px;object-fit:contain;background:#edf0f5}.recommendation .meta{font-size:12px;color:#586579;margin-top:6px}@media(max-width:700px){.pair{grid-template-columns:1fr}}
</style></head><body><header><h1>ATR / Audit photo comparison</h1><div>Choose a JSC, domain, and parameter to retrieve their linked audit and ATR photos.</div></header><main>
<section><div class="filters"><label>Picture to classify<input id="pictureFile" type="file" accept="image/jpeg,image/png,image/webp"></label><button id="classifyPicture">Classify picture</button></div><div id="pictureStatus" class="muted">Select JSC, domain, parameter, and a picture, then classify it as positive or not.</div></section>
<section id="recommendationPanel" hidden><h2>Top ATR picture recommendations</h2><div id="recommendationNote" class="muted"></div><div id="recommendations" class="recommendations"></div></section>
<section><div class="filters"><label>Browse ATR_csv.csv<input id="csvFile" type="file" accept=".csv,text/csv"></label><button id="upload">Load ATR CSV</button><label>Browse ratings / YOLO predictions CSV<input id="ratingsFile" type="file" accept=".csv,text/csv"></label><button id="uploadRatings">Load ratings</button><button id="runClassifier">Classify ATR photos for selected JSC</button></div><div id="fileStatus" class="muted">Using the default ATR CSV until another file is selected.</div><div id="ratingsStatus" class="muted">ATR class labels are mapped with PositiveNegativeRanking.csv. Classifier runs on the selected JSC's ATR photo URLs.</div></section><section><div class="filters"><label>JSC<select id="jsc"></select></label><label>Domain<select id="domain"></select></label><label>Parameter<select id="parameter"></select></label><label>Audit cycle (optional)<select id="cycle"><option value="">All cycles</option></select></label><button id="load">Load comparisons</button></div></section><section id="status" class="muted">Loading filters…</section><div id="results"></div></main>
<script>
const $=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function setOptions(id,values,placeholder){$(id).innerHTML=(placeholder?`<option value="">${esc(placeholder)}</option>`:'')+values.map(v=>`<option value="${esc(v)}">${esc(v)}</option>`).join('')}
async function updateFilters(level){const j=$('jsc').value,d=$('domain').value,q=new URLSearchParams();if(level!=='init'&&j)q.set('jsc',j);if(level==='domain'&&d)q.set('domain',d);const r=await fetch('/api/filters?'+q);if(!r.ok)throw Error(await r.text());const f=await r.json();if(level==='init')setOptions('jsc',f.jscs);if(level==='init'||level==='jsc'){setOptions('domain',f.domains);setOptions('parameter',f.parameters)}else setOptions('parameter',f.parameters);setOptions('cycle',f.audit_cycles,'All cycles')}
async function init(){try{await updateFilters('init');$('jsc').onchange=async()=>{try{await updateFilters('jsc');await load()}catch(e){$('status').textContent='Could not update filters: '+e.message}};$('domain').onchange=async()=>{try{await updateFilters('domain');await load()}catch(e){$('status').textContent='Could not update filters: '+e.message}};$('parameter').onchange=load;$('cycle').onchange=load;$('upload').onclick=uploadCsv;$('uploadRatings').onclick=uploadRatings;$('runClassifier').onclick=runClassifier;await load()}catch(e){$('status').textContent='Could not load filters: '+e.message}}
async function uploadCsv(){const file=$('csvFile').files[0];if(!file){$('fileStatus').textContent='Choose an ATR CSV first.';return}const form=new FormData();form.append('file',file);$('fileStatus').textContent='Loading '+file.name+'…';try{const r=await fetch('/api/load-atr-csv',{method:'POST',body:form});if(!r.ok)throw Error(await r.text());const result=await r.json();$('fileStatus').textContent=`Loaded ${result.filename}: ${result.records_loaded.toLocaleString()} records`;await updateFilters('init');await load()}catch(e){$('fileStatus').textContent='Could not load CSV: '+e.message}}
async function uploadRatings(){const file=$('ratingsFile').files[0];if(!file){$('ratingsStatus').textContent='Choose a ratings CSV first.';return}const form=new FormData();form.append('file',file);$('ratingsStatus').textContent='Loading '+file.name+'…';try{const r=await fetch('/api/load-ratings-csv',{method:'POST',body:form});if(!r.ok)throw Error(await r.text());const result=await r.json();$('ratingsStatus').textContent=`Loaded ${result.filename}: ${result.pictures_with_ratings.toLocaleString()} rated pictures`;await load()}catch(e){$('ratingsStatus').textContent='Could not load ratings: '+e.message}}
async function runClassifier(){const j=$('jsc').value;if(!j){$('ratingsStatus').textContent='Select a JSC first.';return}const b=$('runClassifier');b.disabled=true;$('ratingsStatus').textContent=`Downloading ATR photos and running classifier for ${j}. This may take a while…`;try{const r=await fetch('/api/run-audit-classifier?'+new URLSearchParams({jsc:j}),{method:'POST'});if(!r.ok)throw Error(await r.text());const result=await r.json();$('ratingsStatus').innerHTML=`Classified ${result.atr_images_downloaded.toLocaleString()} ATR photos for ${esc(result.jsc)}; ${result.pictures_with_ratings.toLocaleString()} predictions loaded (${result.images_skipped} skipped). ${esc(result.message)} <a href="/api/classifier-logs/${encodeURIComponent(result.log_file)}">Download classification log CSV</a>`;await load()}catch(e){$('ratingsStatus').textContent='Classifier error: '+e.message}finally{b.disabled=false}}
const statusLabel=s=>({positive:'Positive',negative:'Negative',neutral:'Neutral',ambiguous:'Ambiguous in rating master',not_in_master:'Not in rating master',not_rated:'Not rated'}[s]||s);
async function classifyPicture(){const j=$('jsc').value,d=$('domain').value,p=$('parameter').value,file=$('pictureFile').files[0];if(!j||!d||!p||!file){$('pictureStatus').textContent='Select a JSC, domain, parameter, and picture first.';return}const button=$('classifyPicture'),form=new FormData();form.append('picture',file);const q=new URLSearchParams({jsc:j,domain:d,parameter:p});button.disabled=true;$('pictureStatus').textContent=`Classifying ${file.name}…`;try{const r=await fetch('/api/classify-picture?'+q,{method:'POST',body:form});if(!r.ok)throw Error(await r.text());const data=await r.json();const labels=data.predictions.map(x=>`${x.model}: ${x.rating} (${x.is_positive?'Positive':'Not positive'})`).join('; ');$('pictureStatus').textContent=`${data.picture}: ${data.is_positive?'Positive':'Not positive'}. ${labels}`;await load()}catch(e){$('pictureStatus').textContent='Could not classify picture: '+e.message}finally{button.disabled=false}}
async function load(){
 const j=$('jsc').value,d=$('domain').value,p=$('parameter').value;
 if(!j||!d||!p)return;
 const q=new URLSearchParams({jsc:j,domain:d,parameter:p});
 if($('cycle').value)q.set('audit_cycle',$('cycle').value);
 $('status').textContent='Loading…';
 try{
  const r=await fetch('/api/atr-audit-comparison?'+q);
  if(!r.ok)throw Error(await r.text());
  const data=await r.json();
  $('status').textContent=`${data.count} matching findings`;
  const recs=data.top_3_recommendations||[];
  $('recommendationPanel').hidden=false;
  $('recommendationNote').textContent=data.positive_candidates_found?`${data.positive_candidates_found} Positive ATR photo(s) found. Ranked by quality, model confidence, then latest period.`:recs.length?'No Positive ATR photo found; showing the best available candidates.':'No ATR photos are available for this selection.';
  $('recommendations').innerHTML=recs.map((c,i)=>{
   const x=c.photo;
   return `<div class="recommendation"><img loading="lazy" src="${esc(x.url)}"><b>#${i+1} · ${esc(statusLabel(x.status))}</b><div class="meta">${esc(c.jsc)} · ${esc(c.domain)} · ${esc(c.parameter)}<br>Record ${esc(c.record_id)} · ${esc(c.audit_month)} · ${esc(c.audit_cycle)}<br>${esc(x.filename)} · ${esc(x.rating)} · quality ${esc(x.quality)} · confidence ${esc(x.confidence)}%</div></div>`;
  }).join('');
  $('results').innerHTML=data.items.map(o=>{
   const groups=[['Audit',o.audit_photos],['ATR',o.atr_photos]].map(([label,photos])=>
    `<div><b>${label} photos</b>${photos.map(x=>`<div class="photo"><img loading="lazy" src="${esc(x.url)}"><div>Photo ${x.slot} · ${esc(x.filename)} ${x.rating?'· '+esc(x.rating):'· no prediction'} ${x.confidence?'· '+esc(x.confidence)+'%':''} ${x.status?`· <span class="status ${esc(x.status)}">${esc(statusLabel(x.status))}</span>`:''}</div></div>`).join('')||'<p class="muted">No photo</p>'}</div>`
   ).join('');
   return `<article class="item"><h3>${esc(o.jsc)} · ${esc(o.domain)} · ${esc(o.parameter)}${o.zone?' · '+esc(o.zone):''}</h3><div class="muted">Record ${esc(o.record_id)} · ${esc(o.audit_month)} · ${esc(o.audit_cycle)} · Audit overall: <span class="status ${esc(o.audit_status)}">${esc(statusLabel(o.audit_status))}</span> · ATR overall: <span class="status ${esc(o.atr_status)}">${esc(statusLabel(o.atr_status))}</span></div><div class="pair">${groups}</div></article>`;
  }).join('')||'<section>No matching findings.</section>';
 }catch(e){$('status').textContent='API error: '+e.message}
}
$('load').onclick=load;$('classifyPicture').onclick=classifyPicture;init();
</script></body></html>"""
