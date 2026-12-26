"""SQL AST & CTE lineage temporal leakage analyzer powered by sqlglot."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from chronolint.config import ChronolintConfig, is_suppressed, parse_inline_ignores
from chronolint.models import Diagnostic, Severity

TIME_COL_TOKENS = (
    "time",
    "timestamp",
    "date",
    "ts",
    "_at",
    "datetime",
    "event_dt",
    "ds",
    "day",
    "hour",
    "month",
)

DIM_TABLE_TOKENS = (
    "dim_",
    "holiday",
    "calendar",
    "weather",
    "lookup",
    "ref_",
    "static_",
    "geo_",
    "region",
    "country",
    "currency",
    "product_meta",
)

_OPTIONAL_WINDOW_EXPRS = tuple(
    cls
    for name in ("FirstValue", "LastValue", "NthValue", "PercentRank", "CumeDist", "Ntile", "NTile")
    if (cls := getattr(exp, name, None)) is not None
)
WINDOW_AGG_TYPES = (exp.AggFunc, *_OPTIONAL_WINDOW_EXPRS)

# Regexes to neutralize dbt Jinja templates while preserving exact newline counts
JINJA_REF_RE = re.compile(r"\{\{\s*ref\(\s*['\"]([^'\"]+)['\"]\s*\)\s*\}\}")
JINJA_SOURCE_RE = re.compile(
    r"\{\{\s*source\(\s*['\"][^'\"]+['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\)\s*\}\}"
)
JINJA_CONFIG_RE = re.compile(r"\{\{\s*config\(.*?\)\s*\}\}", re.DOTALL | re.IGNORECASE)
JINJA_EXPR_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
JINJA_BLOCK_RE = re.compile(r"\{%.*?%\}", re.DOTALL)
JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)


def preprocess_dbt_jinja(sql_text: str) -> str:
    """Replace dbt Jinja blocks with valid SQL placeholders while preserving line numbers."""
    text = JINJA_REF_RE.sub(r"\1", sql_text)
    text = JINJA_SOURCE_RE.sub(r"\1", text)

    def _keep_newlines(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    text = JINJA_CONFIG_RE.sub(_keep_newlines, text)
    text = JINJA_COMMENT_RE.sub(_keep_newlines, text)
    text = JINJA_BLOCK_RE.sub(_keep_newlines, text)
    text = JINJA_EXPR_RE.sub(lambda m: "dbt_placeholder" + _keep_newlines(m), text)
    return text


def _looks_like_time_column(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in TIME_COL_TOKENS)


def _looks_like_dim_table(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in DIM_TABLE_TOKENS)


def _looks_like_forecast_or_deterministic(col_names: list[str]) -> bool:
    if not col_names:
        return False
    return all(
        c.lower().startswith(("forecast_", "pred_", "planned_", "scheduled_"))
        for c in col_names
    )


def _find_line_number(source_lines: list[str], needles: list[str], default_line: int = 1) -> int:
    """Locate the first source line matching any candidate needle (case-insensitive)."""
    for needle in needles:
        if not needle:
            continue
        low_needle = needle.lower()
        for idx, line in enumerate(source_lines, start=1):
            stripped = line.strip()
            if stripped.startswith("--"):
                continue
            if low_needle in line.lower():
                return idx
    return default_line


def _extract_cte_target_aliases(stmt: exp.Expression, target_cols: set[str]) -> set[str]:
    """Propagate target column names through CTE SELECT aliases (lightweight column lineage)."""
    tainted = set(target_cols)
    for cte in stmt.find_all(exp.CTE):
        select = cte.this
        if not isinstance(select, exp.Select):
            continue
        for proj in select.expressions:
            alias_name = proj.alias.lower() if isinstance(proj, exp.Alias) else ""
            if not alias_name:
                continue
            # If alias derives from an unlagged tainted column, propagate taint
            inner = proj.this if isinstance(proj, exp.Alias) else proj
            if isinstance(inner, exp.Lag):
                continue
            if isinstance(inner, exp.Window) and _window_is_strictly_past(inner):
                continue
            referenced = {c.name.lower() for c in inner.find_all(exp.Column)}
            if referenced.intersection(tainted):
                tainted.add(alias_name)
    return tainted


def _window_is_strictly_past(window: exp.Window) -> bool:
    """Return True if a window frame ends strictly before CURRENT ROW (e.g. 1 PRECEDING)."""
    spec = window.args.get("spec")
    if not isinstance(spec, exp.WindowSpec):
        return False
    end_side = str(spec.args.get("end_side") or "").upper()
    end_val = str(spec.args.get("end") or "").upper()
    if end_side == "PRECEDING":
        return True
    if end_val == "CURRENT ROW":
        return False
    return False


def _window_has_following(window: exp.Window) -> bool:
    spec = window.args.get("spec")
    if not isinstance(spec, exp.WindowSpec):
        return False
    start_side = str(spec.args.get("start_side") or "").upper()
    end_side = str(spec.args.get("end_side") or "").upper()
    return start_side == "FOLLOWING" or end_side == "FOLLOWING"


def _order_by_is_descending_time(order: exp.Order | None) -> str | None:
    if order is None:
        return None
    for ordered in order.expressions:
        if ordered.args.get("desc"):
            cols = [c.name for c in ordered.find_all(exp.Column)]
            for cname in cols:
                if _looks_like_time_column(cname):
                    return cname
    return None


def analyze_sql(
    sql_text: str,
    path: str = "<sql>",
    config: ChronolintConfig | None = None,
    line_offset: int = 0,
    rule_override_prefix: str | None = None,
) -> list[Diagnostic]:
    """Parse SQL into sqlglot ASTs and return all temporal & target leakage diagnostics."""
    cfg = config or ChronolintConfig()
    cleaned_sql = preprocess_dbt_jinja(sql_text)
    source_lines = sql_text.splitlines()
    inline_ignores = parse_inline_ignores(source_lines)

    try:
        statements = sqlglot.parse(cleaned_sql, read=cfg.dialect)
    except sqlglot.errors.ParseError:
        try:
            statements = sqlglot.parse(cleaned_sql)
        except Exception:
            return []

    diagnostics: list[Diagnostic] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(rule_id: str, severity: Severity, line: int, message: str, suggestion: str) -> None:
        actual_line = line + line_offset
        if is_suppressed(rule_id, line, cfg, inline_ignores):
            return
        if rule_override_prefix and is_suppressed(rule_override_prefix, line, cfg, inline_ignores):
            return
        key = (rule_id, actual_line, message)
        if key in seen_keys:
            return
        seen_keys.add(key)
        snippet = source_lines[line - 1].strip() if 1 <= line <= len(source_lines) else ""
        diagnostics.append(
            Diagnostic(
                rule_id=rule_id,
                severity=severity,
                path=path,
                line=actual_line,
                col=1,
                message=message,
                suggestion=suggestion,
                language="sql",
                snippet=snippet,
            )
        )

    for stmt in statements:
        if stmt is None:
            continue

        tainted_targets = _extract_cte_target_aliases(stmt, cfg.target_columns)

        # CL001: LEAD() or LAG() with negative offset
        for lead_node in stmt.find_all(exp.Lead):
            col_names = [c.name for c in lead_node.find_all(exp.Column)]
            line = _find_line_number(source_lines, ["lead(", *(col_names[:1])])
            _emit(
                "CL001",
                Severity.ERROR,
                line,
                f"Future lookahead function `{lead_node.sql(dialect=cfg.dialect)}` reads future rows.",
                "Replace LEAD() with LAG() or move this column into a separate label-only table.",
            )

        for lag_node in stmt.find_all(exp.Lag):
            offset = lag_node.args.get("offset")
            if isinstance(offset, exp.Neg):
                line = _find_line_number(source_lines, ["lag(", lag_node.sql(dialect=cfg.dialect)])
                _emit(
                    "CL001",
                    Severity.ERROR,
                    line,
                    f"Negative LAG offset `{lag_node.sql(dialect=cfg.dialect)}` peeks into future rows.",
                    "Use a strictly positive lag offset (e.g., LAG(col, 1) or LAG(col, 24)).",
                )

        # CL002 & CL006: Window functions (unbounded, FOLLOWING, or ORDER BY time DESC)
        for win in stmt.find_all(exp.Window):
            func = win.this
            order = win.args.get("order")
            desc_time_col = _order_by_is_descending_time(order)

            # CL006: Descending time order flips PRECEDING/LAG into the future!
            if desc_time_col and (isinstance(func, exp.Lag) or isinstance(func, WINDOW_AGG_TYPES)):
                line = _find_line_number(source_lines, ["desc", func.sql(dialect=cfg.dialect)])
                _emit(
                    "CL006",
                    Severity.ERROR,
                    line,
                    f"Window `{func.sql(dialect=cfg.dialect)}` uses `ORDER BY {desc_time_col} DESC`, causing LAG/PRECEDING to read future timestamps.",
                    f"Sort chronologically (`ORDER BY {desc_time_col} ASC`) with `ROWS BETWEEN ... PRECEDING AND 1 PRECEDING`.",
                )

            if not isinstance(func, WINDOW_AGG_TYPES):
                continue

            agg_cols = [c.name for c in func.find_all(exp.Column)]
            # Skip known day-ahead forecast columns partitioned by delivery date
            if _looks_like_forecast_or_deterministic(agg_cols) and order is None:
                continue

            if _window_has_following(win):
                line = _find_line_number(source_lines, ["following", func.sql(dialect=cfg.dialect)])
                _emit(
                    "CL002",
                    Severity.ERROR,
                    line,
                    f"Window `{win.sql(dialect=cfg.dialect)}` uses a FOLLOWING frame that leaks future rows.",
                    "End the window frame at `1 PRECEDING` or `CURRENT ROW` (never FOLLOWING).",
                )
            elif order is None:
                line = _find_line_number(
                    source_lines,
                    [func.sql(dialect=cfg.dialect), "over (", "over("],
                )
                _emit(
                    "CL002",
                    Severity.ERROR,
                    line,
                    f"Unbounded window `{win.sql(dialect=cfg.dialect)}` lacks `ORDER BY` and aggregates future + past rows together.",
                    "Add `ORDER BY <timestamp> ASC ROWS BETWEEN <N> PRECEDING AND 1 PRECEDING`.",
                )
            else:
                # Ordered window without explicit frame defaults to RANGE UNBOUNDED PRECEDING AND CURRENT ROW;
                # flag LAST_VALUE without explicit frame or FIRST_VALUE on DESC
                if isinstance(func, exp.LastValue) and win.args.get("spec") is None:
                    line = _find_line_number(source_lines, ["last_value", func.sql(dialect=cfg.dialect)])
                    _emit(
                        "CL002",
                        Severity.WARNING,
                        line,
                        f"`LAST_VALUE` window `{win.sql(dialect=cfg.dialect)}` has no explicit frame bound.",
                        "Specify an explicit causal frame such as `ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING`.",
                    )

        # CL003: Uncorrelated global scalar aggregation subquery inside SELECT
        for select in stmt.find_all(exp.Select):
            for proj in select.expressions:
                for subq in proj.find_all(exp.Subquery):
                    inner_sel = subq.this
                    if not isinstance(inner_sel, exp.Select):
                        continue
                    has_agg = any(True for _ in inner_sel.find_all(exp.AggFunc))
                    if not has_agg:
                        continue
                    where = inner_sel.args.get("where")
                    has_time_bound = False
                    if where is not None:
                        for cmp in where.find_all((exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Between)):
                            if any(_looks_like_time_column(c.name) for c in cmp.find_all(exp.Column)):
                                has_time_bound = True
                                break
                    if not has_time_bound:
                        sub_sql = subq.sql(dialect=cfg.dialect)
                        line = _find_line_number(source_lines, [sub_sql[:30], "select avg", "select std", "select max", "select min", "select sum"])
                        _emit(
                            "CL003",
                            Severity.ERROR,
                            line,
                            f"Global scalar subquery `{sub_sql}` aggregates full-table statistics without a point-in-time WHERE bound.",
                            "Restrict the subquery with `WHERE t2.<ts> < t1.<ts>` or compute scaling inside a post-split pipeline.",
                        )

        # CL004: Non-causal JOIN between non-dimension tables without temporal inequality or ASOF
        for select in stmt.find_all(exp.Select):
            joins = select.args.get("joins") or []
            if not joins:
                continue
            where = select.args.get("where")
            where_has_time_cmp = False
            if where is not None:
                for cmp in where.find_all((exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Between)):
                    if any(_looks_like_time_column(c.name) for c in cmp.find_all(exp.Column)):
                        where_has_time_cmp = True
                        break

            for join in joins:
                kind = str(join.args.get("kind") or "").upper()
                if "ASOF" in kind:
                    continue
                joined_table = join.this
                tbl_name = joined_table.name if isinstance(joined_table, exp.Table) else ""
                if tbl_name and _looks_like_dim_table(tbl_name):
                    continue
                on_clause = join.args.get("on")
                if on_clause is None:
                    continue
                # Check if ON joins on an equality of timestamp (exact hourly alignment like g.ts = w.ts is safe!)
                on_cols = [c.name for c in on_clause.find_all(exp.Column)]
                has_time_in_on = any(_looks_like_time_column(c) for c in on_cols)
                has_entity_key = any(
                    c.lower().endswith("_id") or c.lower() in {"id", "user", "customer", "account", "device"}
                    for c in on_cols
                )
                if has_entity_key and not has_time_in_on and not where_has_time_cmp:
                    line = _find_line_number(source_lines, [tbl_name, "join "])
                    _emit(
                        "CL004",
                        Severity.WARNING,
                        line,
                        f"Entity-key JOIN to `{tbl_name or 'table'}` has no point-in-time condition (`<=` / `ASOF`).",
                        "Add a temporal condition (e.g., `AND right.updated_at <= left.event_time`) or use `ASOF JOIN` to prevent future state leakage.",
                    )

        # CL005: Target/label column used in a feature transformation expression without causal lag
        # Inspect final/top-level SELECT projections
        top_select = stmt if isinstance(stmt, exp.Select) else stmt.find(exp.Select)
        if isinstance(top_select, exp.Select):
            # If there are CTEs, check the outermost SELECT specifically
            outer_select = stmt.this if isinstance(stmt, exp.Create) and isinstance(stmt.this, exp.Select) else stmt
            if not isinstance(outer_select, exp.Select):
                outer_select = top_select
            for proj in outer_select.expressions:
                alias_name = proj.alias.lower() if isinstance(proj, exp.Alias) else ""
                expr = proj.this if isinstance(proj, exp.Alias) else proj
                # Raw passthrough of the target column itself (e.g. `SELECT target, ...`) is expected!
                if isinstance(expr, exp.Column) and expr.name.lower() in cfg.target_columns:
                    continue
                # Causal LAG(target, k) or strictly-PRECEDING window on target is valid!
                if isinstance(expr, exp.Lag):
                    continue
                if isinstance(expr, exp.Window) and _window_is_strictly_past(expr):
                    continue

                # Check if a tainted target column appears in a derived feature expression
                expr_cols = {c.name.lower() for c in expr.find_all(exp.Column)}
                # Exclude columns strictly inside a causal LAG or strictly-past Window
                safe_cols: set[str] = set()
                for lag_n in expr.find_all(exp.Lag):
                    if not isinstance(lag_n.args.get("offset"), exp.Neg):
                        safe_cols.update(c.name.lower() for c in lag_n.find_all(exp.Column))
                for win_n in expr.find_all(exp.Window):
                    if _window_is_strictly_past(win_n):
                        safe_cols.update(c.name.lower() for c in win_n.find_all(exp.Column))

                leaked = (expr_cols - safe_cols).intersection(tainted_targets)
                if leaked and alias_name not in cfg.target_columns:
                    leaked_str = ", ".join(sorted(leaked))
                    line = _find_line_number(source_lines, [alias_name, *sorted(leaked)])
                    _emit(
                        "CL005",
                        Severity.ERROR,
                        line,
                        f"Derived feature `{alias_name or expr.sql(dialect=cfg.dialect)}` uses unlagged target/label column(s): {leaked_str}.",
                        "Remove target/label columns from feature expressions or wrap them in a strictly causal LAG() / PRECEDING window.",
                    )

    return diagnostics
