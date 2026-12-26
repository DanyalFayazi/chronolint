"""Command-line interface for chronolint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chronolint import __version__
from chronolint.config import load_config
from chronolint.formatters import format_json, format_sarif, format_text
from chronolint.models import RULES
from chronolint.scanner import scan_paths


def _cmd_rules() -> int:
    print(f"{'RULE':<8} {'LANG':<8} {'SEVERITY':<9} TITLE")
    print("-" * 76)
    for spec in RULES.values():
        print(f"{spec.rule_id:<8} {spec.language:<8} {spec.default_severity.value:<9} {spec.title}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronolint",
        description="Static analyzer for temporal and target data leakage in SQL (dbt/DuckDB/Postgres) and Python ML pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"chronolint {__version__}")

    sub = parser.add_subparsers(dest="command")

    chk = sub.add_parser("check", help="Scan SQL and Python files/directories for temporal data leakage.")
    chk.add_argument(
        "paths",
        nargs="*",
        default=["."],
        help="Files or directories to scan (default: current directory).",
    )
    chk.add_argument(
        "--dialect",
        default=None,
        help="SQLGlot dialect (duckdb, postgres, snowflake, bigquery, spark, mysql, tsql).",
    )
    chk.add_argument(
        "--target-cols",
        default=None,
        help="Comma-separated target/label column names to track for leakage (e.g. price_eur_mwh,is_fraud).",
    )
    chk.add_argument(
        "--ignore",
        default=None,
        help="Comma-separated rule IDs to ignore (e.g. CL004,CL106).",
    )
    chk.add_argument(
        "--format",
        choices=("text", "json", "sarif"),
        default="text",
        help="Output format (default: text).",
    )
    chk.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on warnings as well as errors.",
    )
    chk.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in text output.",
    )

    sub.add_parser("rules", help="List all supported SQL and Python leakage rules.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "rules":
        return _cmd_rules()

    if args.command != "check":
        parser.print_help()
        return 0

    first_path = Path(args.paths[0])
    start_dir = first_path if first_path.is_dir() else first_path.parent
    cfg = load_config(start_dir)

    if args.dialect:
        cfg.dialect = args.dialect
    if args.target_cols:
        cfg.target_columns.update(
            c.strip().lower() for c in args.target_cols.split(",") if c.strip()
        )
    if args.ignore:
        cfg.ignore_rules.update(r.strip().upper() for r in args.ignore.split(",") if r.strip())
    if args.strict:
        cfg.strict = True

    result = scan_paths(args.paths, config=cfg)

    if args.format == "json":
        print(format_json(result))
    elif args.format == "sarif":
        print(format_sarif(result, version=__version__))
    else:
        print(format_text(result, use_color=False if args.no_color else None))

    if result.error_count > 0:
        return 1
    if cfg.strict and result.warning_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
