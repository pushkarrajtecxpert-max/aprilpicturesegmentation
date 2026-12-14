from __future__ import annotations

import asyncio
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone

from .config import ROOT, Settings
from .repository import PortalRepository
from .security import redact


TEST_TARGETS = {
    "all": ["api_testing/tests"],
    "root": ["api_testing/tests/test_api.py::test_root_returns_browser_page"],
    "openapi-discovery": ["api_testing/tests/test_api.py::test_openapi_discovers_all_documented_routes"],
    "openapi-probes": ["api_testing/tests/test_api.py::test_generated_openapi_safe_probes"],
    "atr-upload-success": ["api_testing/tests/test_api.py::test_load_atr_csv_success"],
    "atr-upload-invalid": ["api_testing/tests/test_api.py::test_load_atr_csv_rejects_invalid_files"],
    "csv-upload-limits": ["api_testing/tests/test_api.py::test_csv_upload_size_limits_without_allocating_large_payload"],
    "ratings-upload-success": ["api_testing/tests/test_api.py::test_load_ratings_csv_success"],
    "ratings-upload-invalid": ["api_testing/tests/test_api.py::test_load_ratings_csv_rejects_invalid_files"],
    "classifier-required-jsc": ["api_testing/tests/test_api.py::test_run_classifier_requires_jsc"],
    "classifier-unknown-jsc": ["api_testing/tests/test_api.py::test_run_classifier_returns_404_for_unknown_jsc"],
    "classifier-missing-script": ["api_testing/tests/test_api.py::test_run_classifier_rejects_missing_script"],
    "classifier-success": ["api_testing/tests/test_api.py::test_run_classifier_success_mocks_download_and_subprocess"],
    "classifier-missing-model": ["api_testing/tests/test_api.py::test_run_classifier_reports_missing_model_failure"],
    "classifier-log": ["api_testing/tests/test_api.py::test_classifier_log_download_and_filename_validation"],
    "filters": ["api_testing/tests/test_api.py::test_filters_return_jsc_domain_parameter_and_cycle_lists"],
    "comparison-required": ["api_testing/tests/test_api.py::test_comparison_requires_jsc_domain_and_parameter"],
    "comparison-results": ["api_testing/tests/test_api.py::test_comparison_returns_audit_atr_status_and_positive_recommendation"],
    "picture-required": ["api_testing/tests/test_api.py::test_picture_classification_requires_jsc_domain_parameter"],
    "picture-invalid-format": ["api_testing/tests/test_api.py::test_picture_classification_rejects_invalid_image_format"],
    "picture-upload-limit": ["api_testing/tests/test_api.py::test_picture_classification_enforces_upload_limit"],
    "picture-success": ["api_testing/tests/test_api.py::test_picture_classification_success_reports_predictions_and_linked_photos"],
    "picture-missing-script": ["api_testing/tests/test_api.py::test_picture_classification_reports_missing_script"],
    "picture-missing-model": ["api_testing/tests/test_api.py::test_picture_classification_reports_missing_model_failure"],
    "picture-missing-records": ["api_testing/tests/test_api.py::test_picture_classification_reports_missing_records"],
    "parameter-ranking-required": ["api_testing/tests/test_api.py::test_parameter_ranking_api_requires_all_four_inputs"],
    "parameter-ranking-image-validation": ["api_testing/tests/test_api.py::test_parameter_ranking_api_validates_image"],
    "parameter-ranking-success": ["api_testing/tests/test_api.py::test_parameter_ranking_api_runs_both_scripts_and_maps_result"],
    "parameter-ranking-missing-model": ["api_testing/tests/test_api.py::test_parameter_ranking_api_reports_missing_model_weights"],
    "parameter-ranking-missing-map": ["api_testing/tests/test_api.py::test_parameter_ranking_api_reports_missing_ranking_map"],
    "data-source-errors": ["api_testing/tests/test_api.py::test_data_source_errors_return_http_500"],
    "unexpected-data-errors": ["api_testing/tests/test_api.py::test_unexpected_data_errors_are_server_errors"],
    "upload-contract": ["api_testing/tests/test_api.py::test_upload_endpoints_use_multipart_request_contract"],
    "sql-integration-check": ["api_testing/tests/test_api.py::test_no_sql_integration_is_configured"],
}


def parse_pytest_summary(output: str) -> tuple[int, int, int]:
    summaries = re.findall(r"(?m)^\s*(.*?)\s+in\s+[\d.]+s\s*$", output)
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    if summaries:
        for count, label in re.findall(
            r"(\d+)\s+(passed|failed|skipped|errors?|warnings?|deselected)",
            summaries[-1],
        ):
            if label in {"passed", "failed", "skipped", "error", "errors"}:
                key = "failed" if label in {"error", "errors"} else label
                counts[key] += int(count)
    return counts["passed"], counts["failed"], counts["skipped"]


class FixedPytestRunner:
    """Runs only the repository's fixed API suite; no user-controlled argv."""

    def __init__(self, repository: PortalRepository, config: Settings):
        self.repository = repository
        self.config = config
        self._lock = asyncio.Lock()
        self._tasks: dict[str, asyncio.Task] = {}

    async def start(self, user_id: str, target: str = "all") -> dict:
        if target not in TEST_TARGETS:
            raise ValueError("Unknown fixed API test target")
        if self._lock.locked():
            raise RuntimeError("A portal test run is already in progress")
        await self._lock.acquire()
        run_id = uuid.uuid4().hex
        started = datetime.now(timezone.utc).isoformat()
        self.repository.add_test_run({
            "id": run_id, "user_id": user_id, "started_at": started, "status": "running"
        })
        task = asyncio.create_task(self._run(run_id, time.monotonic(), target))
        self._tasks[run_id] = task
        return {"id": run_id, "status": "running", "started_at": started}

    async def _run(self, run_id: str, started_clock: float, target: str) -> None:
        start = time.monotonic()
        process = None
        collector = None
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "pytest", "-q", *TEST_TARGETS[target],
                cwd=str(ROOT), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            async def collect_bounded_output() -> bytes:
                chunks: list[bytes] = []
                saved = 0
                while True:
                    chunk = await process.stdout.read(4096)
                    if not chunk:
                        break
                    if saved < self.config.test_output_limit:
                        kept = chunk[:self.config.test_output_limit - saved]
                        chunks.append(kept)
                        saved += len(kept)
                return b"".join(chunks)
            collector = asyncio.create_task(collect_bounded_output())
            try:
                await asyncio.wait_for(process.wait(), timeout=900)
                timed_out = False
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                timed_out = True
            output_bytes = await collector
            output = output_bytes.decode("utf-8", errors="replace")
            output = re.sub(
                r"(?i)(authorization|cookie|token|password|secret|api[_-]?key)\s*[:=]\s*\S+",
                r"\1=[REDACTED]", output,
            )
            output = str(redact(output))[-self.config.test_output_limit:]
            passed, failed, skipped = parse_pytest_summary(output)
            status = "timed_out" if timed_out else ("passed" if process.returncode == 0 else "failed")
            self.repository.update_test_run(run_id, {
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "status": status, "total": passed + failed + skipped,
                "passed": passed, "failed": failed, "skipped": skipped,
                "duration_seconds": round(time.monotonic() - started_clock, 3),
                "output": output,
            })
        except asyncio.CancelledError:
            if process and process.returncode is None:
                process.kill()
                await process.wait()
            if collector and not collector.done():
                collector.cancel()
                await asyncio.gather(collector, return_exceptions=True)
            raise
        except Exception:
            self.repository.update_test_run(run_id, {
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "status": "failed", "duration_seconds": round(time.monotonic() - start, 3),
                "output": "The fixed test run could not be completed.",
            })
        finally:
            self._tasks.pop(run_id, None)
            self._lock.release()

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
