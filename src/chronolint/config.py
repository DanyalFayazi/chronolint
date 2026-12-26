"""Configuration loading from pyproject.toml and inline suppression parsing."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    tomllib = None  # type: ignore[assignment]

DEFAULT_TARGET_COLUMNS = frozenset(
    {
        "target",
        "label",
        "is_fraud",
        "fraud_flag",
        "is_churned",
        "churned",
        "churn_flag",
        "default_flag",
        "is_default",
        "y_true",
    }
)

DEFAULT_EXCLUDES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)

INLINE_IGNORE_RE = re.compile(
    r"(?:#|--)\s*chronolint:\s*ignore(?:\[([A-Z0-9,\s]+)\])?",
    re.IGNORECASE,
)


@dataclass
class ChronolintConfig:
    dialect: str = "duckdb"
    target_columns: set[str] = field(default_factory=lambda: set(DEFAULT_TARGET_COLUMNS))
    ignore_rules: set[str] = field(default_factory=set)
    exclude_dirs: set[str] = field(default_factory=lambda: set(DEFAULT_EXCLUDES))
    strict: bool = False  # If True, warnings also produce non-zero exit code


def load_config(start_dir: Path | None = None) -> ChronolintConfig:
    """Discover and load [tool.chronolint] from nearest pyproject.toml."""
    cfg = ChronolintConfig()
    if tomllib is None:
        return cfg

    search_root = (start_dir or Path.cwd()).resolve()
    candidates = [search_root, *search_root.parents]
    for parent in candidates:
        toml_path = parent / "pyproject.toml"
        if not toml_path.is_file():
            continue
        try:
            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except Exception:
            break
        section = data.get("tool", {}).get("chronolint")
        if isinstance(section, dict):
            if "dialect" in section:
                cfg.dialect = str(section["dialect"])
            if "target_columns" in section:
                cfg.target_columns.update(str(c).lower() for c in section["target_columns"])
            if "ignore" in section:
                cfg.ignore_rules.update(str(r).upper() for r in section["ignore"])
            if "exclude" in section:
                cfg.exclude_dirs.update(str(d) for d in section["exclude"])
            if "strict" in section:
                cfg.strict = bool(section["strict"])
        break
    return cfg


def parse_inline_ignores(source_lines: list[str]) -> dict[int, set[str] | None]:
    """Map 1-based line numbers to ignored rule IDs (None means ignore all rules on that line)."""
    ignores: dict[int, set[str] | None] = {}
    for idx, line in enumerate(source_lines, start=1):
        match = INLINE_IGNORE_RE.search(line)
        if not match:
            continue
        group = match.group(1)
        if not group:
            ignores[idx] = None
        else:
            rules = {tok.strip().upper() for tok in group.split(",") if tok.strip()}
            ignores[idx] = rules
    return ignores


def is_suppressed(
    rule_id: str,
    line: int,
    config: ChronolintConfig,
    inline_ignores: dict[int, set[str] | None],
) -> bool:
    """Return True if rule_id is suppressed globally or via inline comment on line/line-1."""
    rid = rule_id.upper()
    if rid in config.ignore_rules:
        return True
    for check_line in (line, line - 1):
        if check_line in inline_ignores:
            allowed = inline_ignores[check_line]
            if allowed is None or rid in allowed:
                return True
    return False
