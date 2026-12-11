from __future__ import annotations

import html
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from api_testing.inventory import build_inventory


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def initialize_history(database: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL,
                total_tests INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                failed INTEGER NOT NULL,
                skipped INTEGER NOT NULL,
                duration_seconds REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS test_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                node_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                method TEXT NOT NULL,
                outcome TEXT NOT NULL,
                status_code INTEGER,
                duration_ms REAL NOT NULL,
                error TEXT NOT NULL
            );
            """
        )


def save_run(database: Path, run: dict[str, Any]) -> list[dict[str, Any]]:
    initialize_history(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run["run_id"], run["started_at"], run["finished_at"],
                run["total_tests"], run["passed"], run["failed"], run["skipped"],
                run["duration_seconds"],
            ),
        )
        for result in run["results"]:
            connection.execute(
                """INSERT INTO test_results
                   (run_id, node_id, endpoint, method, outcome, status_code, duration_ms, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run["run_id"], result["node_id"], result["endpoint"], result["method"],
                    result["outcome"], result["status_code"], result["duration_ms"],
                    result["error"],
                ),
            )
        history = [
            {
                "run_id": row[0],
                "started_at": row[1],
                "total_tests": row[2],
                "passed": row[3],
                "failed": row[4],
                "duration_seconds": row[5],
            }
            for row in connection.execute(
                """SELECT run_id, started_at, total_tests, passed, failed, duration_seconds
                   FROM runs ORDER BY started_at DESC LIMIT 50"""
            )
        ]
    return history


def endpoint_summary(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for result in results:
        key = (result["method"], result["endpoint"])
        groups.setdefault(key, []).append(result)
    return [
        {
            "method": method,
            "endpoint": endpoint,
            "tests": len(rows),
            "passed": sum(row["outcome"] == "passed" for row in rows),
            "failed": sum(row["outcome"] == "failed" for row in rows),
            "mean_ms": round(mean(row["duration_ms"] for row in rows), 3),
            "statuses": ", ".join(
                str(status) for status in sorted({row["status_code"] for row in rows if row["status_code"] is not None})
            ),
        }
        for (method, endpoint), rows in sorted(groups.items())
    ]


def write_html_report(path: Path, run: dict[str, Any], history: list[dict[str, Any]]) -> None:
    endpoints = endpoint_summary(run["results"])
    inventory = build_inventory()
    endpoint_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row['method'])}</td><td>{html.escape(row['endpoint'])}</td>"
        f"<td>{row['tests']}</td><td>{row['passed']}</td><td>{row['failed']}</td>"
        f"<td>{html.escape(row['statuses'])}</td><td>{row['mean_ms']:.3f}</td></tr>"
        for row in endpoints
    )
    result_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row['outcome'])}</td><td>{html.escape(row['method'])}</td>"
        f"<td>{html.escape(row['endpoint'])}</td><td>{html.escape(row['node_id'])}</td>"
        f"<td>{html.escape(str(row['status_code'] or '-'))}</td>"
        f"<td>{row['duration_ms']:.3f}</td><td>{html.escape(row['error'])}</td></tr>"
        for row in run["results"]
    )
    history_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row['run_id'])}</td><td>{html.escape(row['started_at'])}</td>"
        f"<td>{row['total_tests']}</td><td>{row['passed']}</td><td>{row['failed']}</td>"
        f"<td>{row['duration_seconds']:.2f}s</td></tr>"
        for row in history
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATR API Test Dashboard</title>
<style>
body{{font:14px system-ui,sans-serif;margin:0;background:#f4f6fa;color:#17233b}}
header{{background:#17233b;color:#fff;padding:22px 4vw}}main{{max-width:1400px;margin:auto;padding:20px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}
.card,section{{background:#fff;border:1px solid #dfe5ef;border-radius:10px;padding:14px;margin:12px 0}}
.value{{font-size:26px;font-weight:700}}.ok{{color:#137543}}.bad{{color:#b42318}}
table{{border-collapse:collapse;width:100%;background:#fff}}th,td{{padding:8px;border:1px solid #dfe5ef;text-align:left;vertical-align:top}}
th{{background:#eef2f8}}.scroll{{overflow:auto}}code{{white-space:nowrap}}
</style></head><body><header><h1>ATR API Test Dashboard</h1>
<div>Run {html.escape(run['run_id'])} · {html.escape(run['started_at'])} · {run['duration_seconds']:.2f}s</div></header>
<main><div class="cards">
<div class="card"><div>Total APIs</div><div class="value">{len(inventory)}</div></div>
<div class="card"><div>Passed tests</div><div class="value ok">{run['passed']}</div></div>
<div class="card"><div>Failed tests</div><div class="value bad">{run['failed']}</div></div>
<div class="card"><div>Total tests</div><div class="value">{run['total_tests']}</div></div>
<div class="card"><div>Average test duration</div><div class="value">{mean([r['duration_ms'] for r in run['results']]) if run['results'] else 0:.2f} ms</div></div>
</div>
<section><h2>Endpoint summary</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Endpoint</th><th>Tests</th><th>Passed</th><th>Failed</th><th>HTTP statuses</th><th>Mean ms</th></tr></thead><tbody>{endpoint_rows}</tbody></table></div></section>
<section><h2>Test results and errors</h2><div class="scroll"><table><thead><tr><th>Result</th><th>Method</th><th>Endpoint</th><th>Test case</th><th>HTTP status</th><th>Duration ms</th><th>Error</th></tr></thead><tbody>{result_rows}</tbody></table></div></section>
<section><h2>Execution history (latest 50)</h2><div class="scroll"><table><thead><tr><th>Run</th><th>Started</th><th>Tests</th><th>Passed</th><th>Failed</th><th>Duration</th></tr></thead><tbody>{history_rows}</tbody></table></div></section>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def write_excel_report(path: Path, run: dict[str, Any], history: list[dict[str, Any]]) -> None:
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary.append(["Metric", "Value"])
    for row in [
        ("Run ID", run["run_id"]),
        ("Started at", run["started_at"]),
        ("Total APIs", len(build_inventory())),
        ("Total tests", run["total_tests"]),
        ("Passed", run["passed"]),
        ("Failed", run["failed"]),
        ("Skipped", run["skipped"]),
        ("Duration seconds", run["duration_seconds"]),
        ("Mean test duration ms", mean([r["duration_ms"] for r in run["results"]]) if run["results"] else 0),
    ]:
        summary.append(list(row))

    tests = workbook.create_sheet("Test Results")
    tests.append(["Outcome", "Method", "Endpoint", "Test case", "HTTP status", "Duration ms", "Error"])
    for row in run["results"]:
        tests.append([
            row["outcome"], row["method"], row["endpoint"], row["node_id"],
            row["status_code"], row["duration_ms"], row["error"],
        ])

    endpoints = workbook.create_sheet("API Inventory")
    endpoints.append(["Method", "Endpoint", "Parameters", "Request body / headers", "Expected response", "HTTP statuses", "Authentication", "Dependencies"])
    for route in build_inventory():
        params = ", ".join(
            f"{item['name']} ({item['in']}{', required' if item['required'] else ''})"
            for item in route["parameters"]
        )
        endpoints.append([
            route["method"], route["path"], params,
            f"{route['request']} {route['headers']}", route["expected_response"],
            route["responses"], route["auth"], route["dependencies"],
        ])

    history_sheet = workbook.create_sheet("History")
    history_sheet.append(["Run ID", "Started at", "Total tests", "Passed", "Failed", "Duration seconds"])
    for row in history:
        history_sheet.append([
            row["run_id"], row["started_at"], row["total_tests"],
            row["passed"], row["failed"], row["duration_seconds"],
        ])

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="17233B")
        for column_cells in sheet.columns:
            width = min(max(max(len(str(cell.value or "")) for cell in column_cells) + 2, 12), 72)
            sheet.column_dimensions[column_cells[0].column_letter].width = width
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def write_json_report(path: Path, run: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
