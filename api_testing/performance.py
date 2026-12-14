from __future__ import annotations

import argparse
import html
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import requests
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"


def percentile(values: list[float], value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * value), len(ordered) - 1)
    return ordered[index]


def get_memory(process_id: int) -> float | None:
    try:
        return psutil.Process(process_id).memory_info().rss / (1024 * 1024)
    except (psutil.Error, OSError):
        return None


def run_probe(base_url: str, index: int, timeout: float) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/filters"
    started = time.perf_counter()
    try:
        response = requests.get(url, timeout=timeout)
        duration_ms = (time.perf_counter() - started) * 1000
    except requests.RequestException as exc:
        return {
            "index": index,
            "method": "GET",
            "endpoint": "/api/filters",
            "status_code": None,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "json_valid": False,
            "error": str(exc),
        }
    try:
        body = response.json()
    except ValueError:
        body = None
    valid_json = isinstance(body, dict) and {"jscs", "domains", "parameters", "audit_cycles"} <= body.keys()
    return {
        "index": index,
        "method": "GET",
        "endpoint": "/api/filters",
        "status_code": response.status_code,
        "duration_ms": round(duration_ms, 3),
        "json_valid": valid_json,
        "error": "" if response.ok and valid_json else response.text[:500],
    }


def optional_classifier_probe(
    base_url: str,
    image_path: Path,
    jsc: str,
    domain: str,
    parameter: str,
    timeout: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                f"{base_url.rstrip('/')}/api/classify-picture",
                params={"jsc": jsc, "domain": domain, "parameter": parameter},
                files={"picture": (image_path.name, image_file, "application/octet-stream")},
                timeout=timeout,
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        try:
            body = response.json()
            valid_json = isinstance(body, dict) and (
                not response.ok or {"predictions", "is_positive"} <= body.keys()
            )
        except ValueError:
            valid_json = False
        return {
            "endpoint": "/api/classify-picture",
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "json_valid": valid_json,
            "error": "" if response.ok else response.text[:500],
            "measurement": "End-to-end upload/classifier latency (not isolated YOLO kernel time).",
        }
    except (OSError, requests.RequestException) as exc:
        return {
            "endpoint": "/api/classify-picture",
            "status_code": None,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "json_valid": False,
            "error": str(exc),
            "measurement": "End-to-end upload/classifier latency (not isolated YOLO kernel time).",
        }


def optional_upload_probe(
    base_url: str,
    file_path: Path,
    endpoint: str,
    timeout: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        with file_path.open("rb") as upload:
            response = requests.post(
                f"{base_url.rstrip('/')}{endpoint}",
                files={"file": (file_path.name, upload, "text/csv")},
                timeout=timeout,
            )
        return {
            "endpoint": endpoint,
            "status_code": response.status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "bytes": file_path.stat().st_size,
            "error": "" if response.ok else response.text[:500],
        }
    except (OSError, requests.RequestException) as exc:
        return {
            "endpoint": endpoint,
            "status_code": None,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "bytes": file_path.stat().st_size if file_path.is_file() else 0,
            "error": str(exc),
        }


def write_performance_reports(result: dict[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "performance_latest.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    probes = result["probes"]
    rows = "".join(
        f"<tr><td>{item['index']}</td><td>{item['status_code'] or '-'}</td>"
        f"<td>{item['duration_ms']:.3f}</td><td>{'valid' if item['json_valid'] else 'invalid'}</td>"
        f"<td>{html.escape(item['error'])}</td></tr>"
        for item in probes
    )
    classifier = result.get("classifier")
    upload = result.get("upload")
    classifier_html = (
        f"<p>Classifier endpoint: HTTP {classifier['status_code'] or '-'} in "
        f"{classifier['duration_ms']:.3f} ms. {html.escape(classifier['measurement'])}</p>"
        if classifier else "<p>Classifier timing not run. Supply --classifier-image to opt in.</p>"
    )
    upload_html = (
        f"<p>Upload endpoint: {html.escape(upload['endpoint'])} · {upload['bytes']} bytes · "
        f"HTTP {upload['status_code'] or '-'} · {upload['duration_ms']:.3f} ms.</p>"
        if upload else "<p>Upload timing not run. Supply --upload-file to opt in.</p>"
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>ATR API performance</title>
<style>body{{font:14px system-ui;margin:24px;color:#17233b}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:7px;text-align:left}}th{{background:#eef2f8}}</style>
<h1>ATR API Performance Results</h1><p>{html.escape(result['started_at'])}</p>
<p>Requests: {result['request_count']} · concurrency: {result['concurrency']} · duration: {result['duration_seconds']:.3f}s · throughput: {result['throughput_rps']:.2f} requests/s</p>
<p>Latency ms: mean {result['mean_ms']:.3f}, p50 {result['p50_ms']:.3f}, p95 {result['p95_ms']:.3f}, p99 {result['p99_ms']:.3f}</p>
<p>Memory MiB: before {result['memory_before_mb']} · after {result['memory_after_mb']} (target PID {result['memory_pid']})</p>
{classifier_html}{upload_html}<table><thead><tr><th>Request</th><th>Status</th><th>Latency ms</th><th>JSON</th><th>Error</th></tr></thead><tbody>{rows}</tbody></table>
</html>"""
    (REPORT_DIR / "performance_latest.html").write_text(page, encoding="utf-8")

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary.append(["Metric", "Value"])
    for key in [
        "started_at", "base_url", "request_count", "concurrency", "duration_seconds",
        "throughput_rps", "mean_ms", "p50_ms", "p95_ms", "p99_ms",
        "memory_pid", "memory_before_mb", "memory_after_mb",
    ]:
        summary.append([key, result.get(key)])
    if classifier:
        summary.append(["classifier_measurement", classifier["measurement"]])
        summary.append(["classifier_status", classifier["status_code"]])
        summary.append(["classifier_latency_ms", classifier["duration_ms"]])
    upload = result.get("upload")
    if upload:
        summary.append(["upload_endpoint", upload["endpoint"]])
        summary.append(["upload_bytes", upload["bytes"]])
        summary.append(["upload_status", upload["status_code"]])
        summary.append(["upload_latency_ms", upload["duration_ms"]])
    details = workbook.create_sheet("Requests")
    details.append(["Index", "Method", "Endpoint", "Status", "Duration ms", "JSON valid", "Error"])
    for row in probes:
        details.append([
            row["index"], row["method"], row["endpoint"], row["status_code"],
            row["duration_ms"], row["json_valid"], row["error"],
        ])
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="17233B")
        for cells in sheet.columns:
            sheet.column_dimensions[cells[0].column_letter].width = min(
                max(max(len(str(cell.value or "")) for cell in cells) + 2, 12), 72
            )
    workbook.save(REPORT_DIR / "performance_latest.xlsx")


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure live API latency, throughput, concurrency, and memory.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument(
        "--classifier-timeout", type=float, default=6 * 60 * 60,
        help="Read timeout in seconds for the opt-in classifier request.",
    )
    parser.add_argument("--pid", type=int, default=os.getpid(), help="Process whose RSS memory to sample.")
    parser.add_argument("--classifier-image", type=Path, help="Opt in to one actual classifier request.")
    parser.add_argument(
        "--upload-file", type=Path,
        help="Opt in to one CSV upload measurement against a disposable test API instance.",
    )
    parser.add_argument(
        "--upload-endpoint",
        choices=["/api/load-atr-csv", "/api/load-ratings-csv"],
        default="/api/load-ratings-csv",
    )
    parser.add_argument("--jsc")
    parser.add_argument("--domain")
    parser.add_argument("--parameter")
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be positive")
    if args.classifier_image and not all((args.jsc, args.domain, args.parameter)):
        parser.error("--classifier-image requires --jsc, --domain, and --parameter")
    if args.upload_file and not args.upload_file.is_file():
        parser.error("--upload-file must name an existing CSV")

    memory_before = get_memory(args.pid)
    started_at = datetime.now(timezone.utc).isoformat()
    clock = time.perf_counter()
    probes = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(run_probe, args.base_url, index, args.timeout)
            for index in range(1, args.requests + 1)
        ]
        for future in as_completed(futures):
            probes.append(future.result())
    duration = time.perf_counter() - clock
    latencies = [item["duration_ms"] for item in probes]
    classifier = None
    if args.classifier_image:
        classifier = optional_classifier_probe(
            args.base_url, args.classifier_image, args.jsc, args.domain, args.parameter,
            args.classifier_timeout,
        )
    upload = None
    if args.upload_file:
        upload = optional_upload_probe(args.base_url, args.upload_file, args.upload_endpoint, args.timeout)
    result = {
        "started_at": started_at,
        "base_url": args.base_url,
        "request_count": args.requests,
        "concurrency": args.concurrency,
        "duration_seconds": round(duration, 3),
        "throughput_rps": round(args.requests / duration, 3) if duration else 0,
        "mean_ms": round(statistics.mean(latencies), 3) if latencies else 0,
        "p50_ms": round(percentile(latencies, 0.50), 3),
        "p95_ms": round(percentile(latencies, 0.95), 3),
        "p99_ms": round(percentile(latencies, 0.99), 3),
        "memory_pid": args.pid,
        "memory_before_mb": round(memory_before, 3) if memory_before is not None else None,
        "memory_after_mb": round(get_memory(args.pid), 3) if get_memory(args.pid) is not None else None,
        "probes": sorted(probes, key=lambda row: row["index"]),
        "classifier": classifier,
        "upload": upload,
    }
    write_performance_reports(result)
    print(json.dumps({key: value for key, value in result.items() if key != "probes"}, indent=2))
    print(f"Performance reports written to {REPORT_DIR}")
    return 0 if all(probe["status_code"] == 200 and probe["json_valid"] for probe in probes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
