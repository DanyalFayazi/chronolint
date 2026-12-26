"""Recursive file discovery and multi-language project scanning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from chronolint.config import ChronolintConfig, load_config
from chronolint.models import Diagnostic, Severity
from chronolint.python_analyzer import analyze_python
from chronolint.sql_analyzer import analyze_sql

SUPPORTED_EXTENSIONS = {".sql", ".py"}


@dataclass(frozen=True)
class ScanResult:
    diagnostics: list[Diagnostic]
    files_scanned: int
    sql_files_scanned: int
    python_files_scanned: int
    elapsed_ms: float

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == Severity.WARNING)


def discover_files(paths: list[Path], config: ChronolintConfig) -> list[Path]:
    """Recursively collect .sql and .py files while skipping excluded directories."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for raw_path in paths:
        p = raw_path.resolve()
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in seen:
                seen.add(p)
                collected.append(p)
            continue

        for candidate in sorted(p.rglob("*")):
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if any(part in config.exclude_dirs for part in candidate.parts):
                continue
            if candidate not in seen:
                seen.add(candidate)
                collected.append(candidate)

    return collected


def scan_file(path: Path, config: ChronolintConfig) -> list[Diagnostic]:
    """Scan a single .sql or .py file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    ext = path.suffix.lower()
    if ext == ".sql":
        return analyze_sql(text, path=str(path), config=config)
    if ext == ".py":
        return analyze_python(text, path=str(path), config=config)
    return []


def scan_paths(
    paths: list[Path | str],
    config: ChronolintConfig | None = None,
) -> ScanResult:
    """Scan one or more files/directories and return aggregated diagnostics and timing."""
    path_objs = [Path(p) for p in paths]
    cfg = config or load_config(path_objs[0] if path_objs and path_objs[0].is_dir() else None)

    t0 = time.perf_counter()
    files = discover_files(path_objs, cfg)
    diagnostics: list[Diagnostic] = []
    n_sql = 0
    n_py = 0

    for fpath in files:
        if fpath.suffix.lower() == ".sql":
            n_sql += 1
        elif fpath.suffix.lower() == ".py":
            n_py += 1
        diagnostics.extend(scan_file(fpath, cfg))

    diagnostics.sort(key=lambda d: (d.path, d.line, d.col, d.rule_id))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ScanResult(
        diagnostics=diagnostics,
        files_scanned=len(files),
        sql_files_scanned=n_sql,
        python_files_scanned=n_py,
        elapsed_ms=round(elapsed_ms, 2),
    )
