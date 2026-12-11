from __future__ import annotations

import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from api_testing.inventory import write_inventory
from api_testing.reporting import (
    new_run_id,
    save_run,
    write_excel_report,
    write_html_report,
    write_json_report,
)


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
DATABASE = ROOT / "results" / "history.sqlite3"


class ResultPlugin:
    def __init__(self) -> None:
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started_clock = time.perf_counter()
        self.results: list[dict[str, Any]] = []

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        report = outcome.get_result()
        report.api_calls = getattr(item, "api_calls", [])

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call":
            outcome = report.outcome
        elif report.when == "setup" and report.outcome in {"failed", "skipped"}:
            outcome = report.outcome
        else:
            return

        calls = getattr(report, "api_calls", [])
        api_call = calls[-1] if calls else {}
        endpoint = urlsplit(api_call.get("url", "")).path or "Not applicable"
        detail = getattr(report, "longreprtext", "") if outcome == "failed" else ""
        if api_call.get("error"):
            detail = api_call["error"]
        self.results.append({
            "node_id": report.nodeid,
            "endpoint": endpoint,
            "method": api_call.get("method", ""),
            "outcome": outcome,
            "status_code": api_call.get("status_code"),
            "duration_ms": round(float(api_call.get("duration_ms", report.duration * 1000)), 3),
            "error": detail,
        })


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory = write_inventory(REPORT_DIR, ROOT / "API_INVENTORY.md")
    (REPORT_DIR / "api_inventory.json").write_text(
        __import__("json").dumps(inventory, indent=2), encoding="utf-8"
    )
    plugin = ResultPlugin()
    exit_code = pytest.main(["-q", str(ROOT / "tests")], plugins=[plugin])
    finished_at = datetime.now(timezone.utc).isoformat()
    results = plugin.results
    run = {
        "run_id": new_run_id(),
        "started_at": plugin.started_at,
        "finished_at": finished_at,
        "total_tests": len(results),
        "passed": sum(result["outcome"] == "passed" for result in results),
        "failed": sum(result["outcome"] == "failed" for result in results),
        "skipped": sum(result["outcome"] == "skipped" for result in results),
        "duration_seconds": round(time.perf_counter() - plugin.started_clock, 3),
        "api_count": len(inventory),
        "results": results,
    }
    history = save_run(DATABASE, run)
    write_json_report(REPORT_DIR / "api_test_results.json", run)
    write_html_report(REPORT_DIR / "api_test_report.html", run, history)
    write_excel_report(REPORT_DIR / "api_test_report.xlsx", run, history)
    shutil.copyfile(REPORT_DIR / "api_test_report.html", ROOT / "dashboard.html")
    print(f"Dashboard: {ROOT / 'dashboard.html'}")
    print(f"Excel report: {REPORT_DIR / 'api_test_report.xlsx'}")
    print(f"History: {DATABASE}")
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
