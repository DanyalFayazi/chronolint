"""Output formatters: Ruff-style terminal text, JSON, and GitHub SARIF 2.1.0."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from chronolint.models import RULES, Severity
from chronolint.scanner import ScanResult

# ANSI escape codes (disabled when not writing to a TTY)
RED = "\033[1;31m"
YELLOW = "\033[1;33m"
CYAN = "\033[36m"
GREEN = "\033[1;32m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _rel_display(path_str: str) -> str:
    try:
        return str(Path(path_str).resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return path_str


def format_text(result: ScanResult, use_color: bool | None = None) -> str:
    """Format diagnostics in a concise Ruff-style terminal report."""
    color = sys.stdout.isatty() if use_color is None else use_color

    def _c(code: str, txt: str) -> str:
        return f"{code}{txt}{RESET}" if color else txt

    lines: list[str] = []
    for d in result.diagnostics:
        sev_col = RED if d.severity == Severity.ERROR else YELLOW
        loc = f"{_rel_display(d.path)}:{d.line}:{d.col}"
        lines.append(
            f"{_c(BOLD, loc)} {_c(sev_col, d.rule_id)} ({d.severity.value}): {d.message}"
        )
        if d.snippet:
            lines.append(f"  {_c(DIM, '|')} {_c(CYAN, d.snippet)}")
        lines.append(f"  {_c(DIM, '-> Fix:')} {d.suggestion}")
        lines.append("")

    if not result.diagnostics:
        lines.append(
            _c(
                GREEN,
                f"chronolint: All checks passed! Scanned {result.files_scanned} file(s) "
                f"({result.sql_files_scanned} SQL, {result.python_files_scanned} Python) in {result.elapsed_ms:.1f} ms.",
            )
        )
    else:
        summary = (
            f"Found {len(result.diagnostics)} issue(s) "
            f"({result.error_count} error(s), {result.warning_count} warning(s)) "
            f"across {result.files_scanned} file(s) in {result.elapsed_ms:.1f} ms."
        )
        lines.append(_c(RED if result.error_count else YELLOW, summary))
    return "\n".join(lines)


def format_json(result: ScanResult) -> str:
    """Serialize scan report to structured JSON."""
    payload = {
        "files_scanned": result.files_scanned,
        "sql_files_scanned": result.sql_files_scanned,
        "python_files_scanned": result.python_files_scanned,
        "elapsed_ms": result.elapsed_ms,
        "error_count": result.error_count,
        "warning_count": result.warning_count,
        "diagnostics": [d.to_dict() for d in result.diagnostics],
    }
    return json.dumps(payload, indent=2)


def format_sarif(result: ScanResult, version: str = "0.1.0") -> str:
    """Serialize scan report to SARIF 2.1.0 for native GitHub Code Scanning PR annotations."""
    rules_sarif = [
        {
            "id": spec.rule_id,
            "name": spec.title,
            "shortDescription": {"text": spec.title},
            "fullDescription": {"text": spec.description},
            "defaultConfiguration": {"level": spec.default_severity.value},
        }
        for spec in RULES.values()
    ]

    results_sarif = [
        {
            "ruleId": d.rule_id,
            "level": d.severity.value,
            "message": {"text": f"{d.message} Suggestion: {d.suggestion}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": _rel_display(d.path).replace("\\", "/")},
                        "region": {"startLine": max(d.line, 1), "startColumn": max(d.col, 1)},
                    }
                }
            ],
        }
        for d in result.diagnostics
    ]

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "chronolint",
                        "version": version,
                        "informationUri": "https://github.com/DanyalFayazi/chronolint",
                        "rules": rules_sarif,
                    }
                },
                "results": results_sarif,
            }
        ],
    }
    return json.dumps(sarif, indent=2)
