"""Python AST & cross-language embedded SQL temporal leakage analyzer."""

from __future__ import annotations

import ast
import re
from dataclasses import replace

from chronolint.config import ChronolintConfig, is_suppressed, parse_inline_ignores
from chronolint.models import Diagnostic, Severity
from chronolint.sql_analyzer import _looks_like_time_column, analyze_sql

PREPROCESSOR_CLASSES = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "TargetEncoder",
        "OrdinalEncoder",
        "OneHotEncoder",
        "LabelEncoder",
        "PCA",
        "TruncatedSVD",
        "TfidfVectorizer",
        "CountVectorizer",
        "KBinsDiscretizer",
    }
)

SPLIT_CALL_NAMES = frozenset(
    {
        "train_test_split",
        "chronological_train_test_split",
        "make_walk_forward_splits",
        "TimeSeriesSplit",
        "GroupKFold",
        "randomSplit",
    }
)

RANDOM_CV_CLASSES = frozenset({"KFold", "StratifiedKFold", "ShuffleSplit", "RepeatedKFold"})

TIME_CONTEXT_HINTS = (
    "timestamp",
    "datetime",
    "date_range",
    "datetime_range",
    "time_series",
    "lag_",
    "rolling(",
    "resample(",
    "shift(",
    "forecast",
    "rowsbetween",
    "rangebetween",
    "withwatermark",
    "event_time",
    "event_dt",
    "merge_asof",
    "join_asof",
    "group_by_dynamic",
    "interpolate_by",
)

NON_DATAFRAME_INTERPOLATE_RECEIVERS = frozenset(
    {"F", "functional", "nn", "torch", "scipy", "np", "numpy", "math"}
)
TENSOR_INTERPOLATE_KWARGS = frozenset(
    {"size", "scale_factor", "mode", "align_corners", "recompute_scale_factor", "antialias"}
)

SQL_CALL_NAMES = frozenset({"execute", "sql", "read_sql", "read_sql_query", "query"})
SQL_SELECT_RE = re.compile(r"\bSELECT\b.+\bFROM\b", re.IGNORECASE | re.DOTALL)


def _get_call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _is_negative_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
            return node.operand.value > 0
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value < 0
    return False


def _is_positive_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
            return node.operand.value > 0
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value > 0
    return False


def _collect_pyspark_context(
    tree: ast.AST,
) -> tuple[set[str], dict[str, str], set[str], bool]:
    """Collect PySpark sql.functions aliases, direct imports, Window aliases, and wildcard flag."""
    func_aliases: set[str] = set()
    direct_funcs: dict[str, str] = {}
    window_aliases: set[str] = set()
    wildcard_funcs = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pyspark.sql.functions":
                    func_aliases.add(alias.asname or "functions")
                elif alias.name == "pyspark.sql.window":
                    window_aliases.add(alias.asname or "window")
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if mod == "pyspark.sql":
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name == "functions":
                        func_aliases.add(local)
                    elif alias.name == "Window":
                        window_aliases.add(local)
            elif mod == "pyspark.sql.functions":
                for alias in node.names:
                    if alias.name == "*":
                        wildcard_funcs = True
                    else:
                        direct_funcs[alias.asname or alias.name] = alias.name
            elif mod == "pyspark.sql.window":
                for alias in node.names:
                    if alias.name in {"Window", "*"}:
                        window_aliases.add(alias.asname or "Window")

    return func_aliases, direct_funcs, window_aliases, wildcard_funcs


def _resolve_pyspark_func(
    node: ast.Call,
    func_aliases: set[str],
    direct_funcs: dict[str, str],
    wildcard_funcs: bool,
) -> str | None:
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        if node.func.value.id in func_aliases:
            return node.func.attr
    elif isinstance(node.func, ast.Name):
        if node.func.id in direct_funcs:
            return direct_funcs[node.func.id]
        if wildcard_funcs:
            return node.func.id
    return None


def _is_target_withcolumn(
    parent_map: dict[ast.AST, ast.AST],
    node: ast.AST,
    target_columns: set[str],
) -> bool:
    """Return True if node is inside `.withColumn('<target>', <expr>)` constructing a label column."""
    prev: ast.AST = node
    curr = parent_map.get(node)
    while curr is not None:
        if isinstance(curr, ast.Call) and _get_call_name(curr) == "withColumn":
            # Ignore when `node` came from the upstream DataFrame receiver (`df.select(...).withColumn(...)`).
            if prev is curr.func:
                return False
            col_arg = (
                curr.args[0]
                if curr.args
                else next((kw.value for kw in curr.keywords if kw.arg == "colName"), None)
            )
            col_name = _extract_string_constant(col_arg) if col_arg is not None else None
            if col_name:
                low = col_name.lower()
                return low in target_columns or "target" in low or "label" in low
            return False
        if isinstance(curr, (ast.stmt, ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        prev = curr
        curr = parent_map.get(curr)
    return False


def _is_future_window_bound(node: ast.AST) -> bool:
    if _is_positive_number(node):
        return True
    if isinstance(node, ast.Attribute) and node.attr in {"unboundedFollowing", "maxsize"}:
        return True
    return False


def _is_pyspark_window_chain(node: ast.Call, window_aliases: set[str]) -> bool:
    """Return True if a call chain originates from PySpark `Window` (e.g. `Window.partitionBy(...).orderBy(...)`)."""
    valid_roots = window_aliases or {"Window"}
    curr: ast.AST = node.func
    while isinstance(curr, ast.Attribute):
        val = curr.value
        if isinstance(val, ast.Name) and val.id in valid_roots:
            return True
        if isinstance(val, ast.Call):
            curr = val.func
        elif isinstance(val, ast.Attribute):
            curr = val
        else:
            break
    return False


def _extract_descending_time_col(
    arg: ast.AST,
    func_aliases: set[str],
    direct_funcs: dict[str, str],
    wildcard_funcs: bool,
) -> str | None:
    """Detect `F.desc('ts')`, `desc('ts')`, or `F.col('ts').desc()` on a time-like column."""
    if not isinstance(arg, ast.Call):
        return None
    pyspark_fn = _resolve_pyspark_func(arg, func_aliases, direct_funcs, wildcard_funcs)
    if pyspark_fn in {"desc", "desc_nulls_first", "desc_nulls_last"} and arg.args:
        col_name = _extract_string_constant(arg.args[0])
        if col_name and _looks_like_time_column(col_name):
            return col_name
    if isinstance(arg.func, ast.Attribute) and arg.func.attr in {
        "desc",
        "desc_nulls_first",
        "desc_nulls_last",
    }:
        recv = arg.func.value
        col_name: str | None = None
        if isinstance(recv, ast.Call) and recv.args:
            col_name = _extract_string_constant(recv.args[0])
        elif isinstance(recv, ast.Subscript):
            col_name = _extract_string_constant(recv.slice)
        if col_name and _looks_like_time_column(col_name):
            return col_name
    return None


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_false_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _find_split_line_in_scope(scope_node: ast.AST) -> int | None:
    """Find earliest train/test split call line within the same function/module scope."""
    earliest: int | None = None
    for child in ast.walk(scope_node):
        if child is not scope_node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.Call):
            cname = _get_call_name(child)
            if cname in SPLIT_CALL_NAMES:
                earliest = child.lineno if earliest is None else min(earliest, child.lineno)
        # Also recognize chronological slicing like `df.iloc[:split]` or `train_df = df[df['ts'] < cutoff]`
        if isinstance(child, ast.Assign):
            for tgt in child.targets:
                if isinstance(tgt, ast.Name) and any(
                    tok in tgt.id.lower() for tok in ("train_df", "x_train", "train_set", "fit_tr")
                ):
                    earliest = child.lineno if earliest is None else min(earliest, child.lineno)
    return earliest


def _collect_preprocessor_vars(scope_node: ast.AST) -> set[str]:
    """Track variable names instantiated from sklearn preprocessors (e.g. `scaler = StandardScaler()`)."""
    names: set[str] = set()
    for node in ast.walk(scope_node):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _get_call_name(node.value) in PREPROCESSOR_CLASSES:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
    return names


def _is_inside_pipeline(parent_map: dict[ast.AST, ast.AST], node: ast.AST) -> bool:
    curr = parent_map.get(node)
    while curr is not None:
        if isinstance(curr, ast.Call) and _get_call_name(curr) in {
            "Pipeline",
            "make_pipeline",
            "ColumnTransformer",
            "make_column_transformer",
        }:
            return True
        curr = parent_map.get(curr)
    return False


def _is_spark_sql_call(node: ast.Call, has_pyspark: bool) -> bool:
    """Return True if a `.sql(...)` call targets SparkSession / SparkSQL."""
    if _get_call_name(node) != "sql" or not isinstance(node.func, ast.Attribute):
        return False
    recv = node.func.value
    if isinstance(recv, ast.Name) and "spark" in recv.id.lower():
        return True
    if isinstance(recv, ast.Attribute) and "spark" in recv.attr.lower():
        return True
    return has_pyspark


def _is_target_name(name: str, target_columns: set[str]) -> bool:
    low = name.lower()
    return (
        low in ({"y", "y_target", "target", "label"} | target_columns)
        or "target" in low
        or "label" in low
    )


def _is_polars_target_expr(
    parent_map: dict[ast.AST, ast.AST],
    node: ast.AST,
    target_columns: set[str],
) -> bool:
    """Return True if a Polars shift expression is aliased or assigned as an explicit target/label."""
    prev: ast.AST = node
    curr = parent_map.get(node)
    while curr is not None:
        if isinstance(curr, ast.Call) and _get_call_name(curr) == "alias" and prev is curr.func:
            alias_arg = (
                curr.args[0]
                if curr.args
                else next((kw.value for kw in curr.keywords if kw.arg == "name"), None)
            )
            alias_name = _extract_string_constant(alias_arg) if alias_arg is not None else None
            if alias_name and _is_target_name(alias_name, target_columns):
                return True
        elif isinstance(curr, ast.keyword) and curr.arg is not None:
            kw_parent = parent_map.get(curr)
            if isinstance(kw_parent, ast.Call) and _get_call_name(kw_parent) in {
                "with_columns",
                "select",
            }:
                return _is_target_name(curr.arg, target_columns)
        elif isinstance(curr, ast.Call) and _get_call_name(curr) in {"with_columns", "select"}:
            return False
        elif isinstance(curr, (ast.stmt, ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        prev = curr
        curr = parent_map.get(curr)
    return False


def _is_non_dataframe_interpolate(node: ast.Call) -> bool:
    """Filter out non-DataFrame interpolate calls such as PyTorch F.interpolate(x, size=...)."""
    if not isinstance(node.func, ast.Attribute):
        return True
    recv = node.func.value
    if isinstance(recv, ast.Name) and recv.id in NON_DATAFRAME_INTERPOLATE_RECEIVERS:
        return True
    if isinstance(recv, ast.Attribute) and recv.attr in NON_DATAFRAME_INTERPOLATE_RECEIVERS:
        return True
    if any(kw.arg in TENSOR_INTERPOLATE_KWARGS for kw in node.keywords):
        return True
    # pandas/Polars .interpolate() takes either 0 positional args or 1 string method name
    if len(node.args) > 1:
        return True
    if len(node.args) == 1 and _extract_string_constant(node.args[0]) is None:
        return True
    return False


def _extract_string_constant(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def analyze_python(
    source_text: str,
    path: str = "<python>",
    config: ChronolintConfig | None = None,
) -> list[Diagnostic]:
    """Parse Python source into an AST and detect ML/temporal leakage + embedded SQL leakage."""
    cfg = config or ChronolintConfig()
    source_lines = source_text.splitlines()
    inline_ignores = parse_inline_ignores(source_lines)

    try:
        tree = ast.parse(source_text, filename=path)
    except SyntaxError:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    low_source = source_text.lower()
    is_temporal_module = any(hint in low_source for hint in TIME_CONTEXT_HINTS)
    pyspark_func_aliases, pyspark_direct_funcs, pyspark_window_aliases, pyspark_wildcard = (
        _collect_pyspark_context(tree)
    )
    has_pyspark = bool(
        pyspark_func_aliases
        or pyspark_direct_funcs
        or pyspark_window_aliases
        or pyspark_wildcard
        or "pyspark" in low_source
    )

    diagnostics: list[Diagnostic] = []
    seen: set[tuple[str, int, str]] = set()

    def _emit(
        rule_id: str,
        severity: Severity,
        line: int,
        col: int,
        message: str,
        suggestion: str,
        language: str = "python",
    ) -> None:
        if is_suppressed(rule_id, line, cfg, inline_ignores):
            return
        key = (rule_id, line, message)
        if key in seen:
            return
        seen.add(key)
        snippet = source_lines[line - 1].strip() if 1 <= line <= len(source_lines) else ""
        diagnostics.append(
            Diagnostic(
                rule_id=rule_id,
                severity=severity,
                path=path,
                line=line,
                col=col + 1,
                message=message,
                suggestion=suggestion,
                language=language,
                snippet=snippet,
            )
        )

    # Track SQL string variables (e.g. `query = "SELECT ..."`) so `con.execute(query)` is scanned too
    sql_var_map: dict[str, tuple[str, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val_str = _extract_string_constant(node.value)
            if val_str and SQL_SELECT_RE.search(val_str):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        sql_var_map[tgt.id] = (val_str, node.value.lineno)

    # Analyze each scope (module + each function) for fit-before-split & global stats
    scopes: list[ast.AST] = [tree] + [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    scope_split_line: dict[ast.AST, int | None] = {s: _find_split_line_in_scope(s) for s in scopes}
    scope_prep_vars: dict[ast.AST, set[str]] = {s: _collect_preprocessor_vars(s) for s in scopes}

    def _enclosing_scope(node: ast.AST) -> ast.AST:
        curr = parent_map.get(node)
        while curr is not None:
            if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return curr
            curr = parent_map.get(curr)
        return tree

    scanned_sql_lines: set[int] = set()

    for node in ast.walk(tree):
        # CL107: Target/label column directly listed inside FEATURE_COLUMNS / feature_cols
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and any(tok in tgt.id.lower() for tok in ("feature_col", "features", "feature_list", "x_cols"))
                    and not any(skip in tgt.id.lower() for skip in ("monitored", "forbidden", "excluded", "diagnostic"))
                ):
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in node.value.elts:
                            sval = _extract_string_constant(elt)
                            if sval and sval.lower() in cfg.target_columns:
                                _emit(
                                    "CL107",
                                    Severity.ERROR,
                                    elt.lineno,
                                    elt.col_offset,
                                    f"Target/label column `{sval}` is included inside feature list `{tgt.id}`.",
                                    f"Remove `{sval}` from `{tgt.id}` or replace with a strictly causal lagged feature.",
                                )

        if not isinstance(node, ast.Call):
            continue

        call_name = _get_call_name(node)
        scope = _enclosing_scope(node)
        split_line = scope_split_line.get(scope)
        prep_vars = scope_prep_vars.get(scope, set()) | scope_prep_vars.get(tree, set())

        # CL101: Backward fill (.bfill(), .backfill(), .fillna(method="bfill"/"backfill"), Polars .backward_fill() / .fill_null(strategy="backward"))
        if call_name in {"bfill", "backfill", "backward_fill"}:
            ffill_hint = "`.forward_fill()`" if call_name == "backward_fill" else "`.ffill()`"
            _emit(
                "CL101",
                Severity.ERROR,
                node.lineno,
                node.col_offset,
                f"Backward fill `.{call_name}()` propagates future observations into past timestamps.",
                f"Use {ffill_hint} or fit an imputer strictly on training data after chronological splitting.",
            )
        elif call_name == "fillna":
            for kw in node.keywords:
                if kw.arg == "method":
                    mval = _extract_string_constant(kw.value)
                    if mval and mval.lower() in {"bfill", "backfill"}:
                        _emit(
                            "CL101",
                            Severity.ERROR,
                            node.lineno,
                            node.col_offset,
                            f"`.fillna(method='{mval}')` leaks future values backward in time.",
                            "Replace with `.ffill()` or a post-split SimpleImputer.",
                        )
            # CL105: Global df.fillna(df.mean() / df.median()) before split
            if node.args and isinstance(node.args[0], ast.Call):
                inner_stat = _get_call_name(node.args[0])
                if inner_stat in {"mean", "median", "mode"} and (
                    split_line is not None and node.lineno < split_line
                ):
                    _emit(
                        "CL105",
                        Severity.WARNING,
                        node.lineno,
                        node.col_offset,
                        f"Global `.fillna(...{inner_stat}())` computed before train/test split leaks test statistics.",
                        "Fit SimpleImputer inside a scikit-learn Pipeline after splitting.",
                    )
        elif call_name == "fill_null":
            strategy_arg = next(
                (kw.value for kw in node.keywords if kw.arg == "strategy"),
                node.args[1] if len(node.args) >= 2 else None,
            )
            sval = _extract_string_constant(strategy_arg) if strategy_arg is not None else None
            if sval and sval.lower() == "backward":
                _emit(
                    "CL101",
                    Severity.ERROR,
                    node.lineno,
                    node.col_offset,
                    "Polars `.fill_null(strategy='backward')` leaks future values backward in time.",
                    "Replace with `.fill_null(strategy='forward')` (or `.forward_fill()`) or impute after splitting.",
                )
            # CL105: Polars global .fill_null(pl.col(...).mean() / .median()) before split
            if node.args and isinstance(node.args[0], ast.Call):
                inner_stat = _get_call_name(node.args[0])
                if inner_stat in {"mean", "median"} and (
                    split_line is not None and node.lineno < split_line
                ):
                    _emit(
                        "CL105",
                        Severity.WARNING,
                        node.lineno,
                        node.col_offset,
                        f"Global `.fill_null(...{inner_stat}())` computed before train/test split leaks test statistics.",
                        "Compute imputation statistics strictly on training data after chronological splitting.",
                    )

        # CL102: Negative shift (.shift(-k) in pandas or Polars)
        if call_name == "shift":
            shift_arg = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg in {"periods", "n"}), None)
            )
            if shift_arg is not None and _is_negative_number(shift_arg):
                # Allow explicit target-creation assignments like `y = df['price'].shift(-24)`
                # or Polars `pl.col('price').shift(-24).alias('y_target')`
                parent = parent_map.get(node)
                is_target_assign = False
                if isinstance(parent, ast.Assign):
                    for t in parent.targets:
                        if isinstance(t, ast.Name) and t.id.lower() in ({"y", "y_target", "target", "label"} | cfg.target_columns):
                            is_target_assign = True
                        elif isinstance(t, ast.Subscript):
                            sl = _extract_string_constant(t.slice)
                            if sl and (sl.lower() in cfg.target_columns or "target" in sl.lower() or "label" in sl.lower()):
                                is_target_assign = True
                if not is_target_assign and not _is_polars_target_expr(
                    parent_map, node, cfg.target_columns
                ):
                    _emit(
                        "CL102",
                        Severity.ERROR,
                        node.lineno,
                        node.col_offset,
                        "Negative `.shift(-k)` pulls future rows into the current feature row.",
                        "Use a positive lag `.shift(+k)` for features (or isolate future targets outside feature tables).",
                    )

        # CL103: Centered rolling window (.rolling(..., center=True))
        if call_name == "rolling":
            for kw in node.keywords:
                if kw.arg == "center" and _is_true_constant(kw.value):
                    _emit(
                        "CL103",
                        Severity.ERROR,
                        node.lineno,
                        node.col_offset,
                        "`.rolling(..., center=True)` includes future timestamps in every rolling statistic.",
                        "Set `center=False` (default) and apply `.shift(1)` if current-row values are not known at prediction time.",
                    )

        # CL104: Preprocessor fit_transform() / fit() called BEFORE train_test_split in same scope
        if call_name in {"fit_transform", "fit"} and isinstance(node.func, ast.Attribute):
            if not _is_inside_pipeline(parent_map, node) and split_line is not None and node.lineno < split_line:
                recv = node.func.value
                is_prep = False
                prep_label = ""
                if isinstance(recv, ast.Call) and _get_call_name(recv) in PREPROCESSOR_CLASSES:
                    is_prep = True
                    prep_label = _get_call_name(recv)
                elif isinstance(recv, ast.Name) and recv.id in prep_vars:
                    is_prep = True
                    prep_label = recv.id
                if is_prep:
                    _emit(
                        "CL104",
                        Severity.ERROR,
                        node.lineno,
                        node.col_offset,
                        f"Preprocessor `{prep_label}.{call_name}()` is called at line {node.lineno} BEFORE train/test split at line {split_line}.",
                        "Split data first and call `.fit_transform(X_train)` / `.transform(X_test)` or wrap inside `sklearn.pipeline.Pipeline`.",
                    )

        # CL106: Random KFold / shuffled train_test_split on temporal dataset
        if is_temporal_module:
            if call_name in RANDOM_CV_CLASSES:
                _emit(
                    "CL106",
                    Severity.WARNING,
                    node.lineno,
                    node.col_offset,
                    f"Random cross-validator `{call_name}` used in a time-series module leaks future observations into training folds.",
                    "Use `TimeSeriesSplit` or a chronological walk-forward splitter with a purge gap.",
                )
            elif call_name == "train_test_split":
                shuffle_kw = next((kw.value for kw in node.keywords if kw.arg == "shuffle"), None)
                if shuffle_kw is None or not _is_false_constant(shuffle_kw):
                    _emit(
                        "CL106",
                        Severity.WARNING,
                        node.lineno,
                        node.col_offset,
                        "`train_test_split()` without `shuffle=False` in a time-series module shuffles future timestamps into training.",
                        "Pass `shuffle=False` (on time-sorted data) or use an explicit chronological cutoff split.",
                    )
            elif call_name == "randomSplit":
                _emit(
                    "CL106",
                    Severity.WARNING,
                    node.lineno,
                    node.col_offset,
                    "PySpark `.randomSplit()` in a time-series module shuffles future timestamps into training splits.",
                    "Split chronologically with a timestamp filter (e.g., `df.filter(F.col('ts') < cutoff)`).",
                )

        # CL109: PySpark lead() or negative lag() lookahead
        pyspark_fn = _resolve_pyspark_func(
            node, pyspark_func_aliases, pyspark_direct_funcs, pyspark_wildcard
        )
        if pyspark_fn == "lead":
            if not _is_target_withcolumn(parent_map, node, cfg.target_columns):
                _emit(
                    "CL109",
                    Severity.ERROR,
                    node.lineno,
                    node.col_offset,
                    "PySpark `lead()` reads future rows into the current feature row.",
                    "Replace `lead()` with strictly causal `lag()` or isolate future targets outside feature tables.",
                )
        elif pyspark_fn == "lag":
            offset_arg = (
                node.args[1]
                if len(node.args) >= 2
                else next((kw.value for kw in node.keywords if kw.arg == "offset"), None)
            )
            if offset_arg is not None and _is_negative_number(offset_arg):
                if not _is_target_withcolumn(parent_map, node, cfg.target_columns):
                    _emit(
                        "CL109",
                        Severity.ERROR,
                        node.lineno,
                        node.col_offset,
                        "PySpark `lag()` with a negative offset peeks into future rows.",
                        "Use a strictly positive lag offset (e.g., `F.lag(col, 1)`).",
                    )

        # CL110: PySpark Window rowsBetween/rangeBetween future end bound or descending time orderBy
        if call_name in {"rowsBetween", "rangeBetween"}:
            end_arg = (
                node.args[1]
                if len(node.args) >= 2
                else next((kw.value for kw in node.keywords if kw.arg == "end"), None)
            )
            if end_arg is not None and _is_future_window_bound(end_arg):
                _emit(
                    "CL110",
                    Severity.ERROR,
                    node.lineno,
                    node.col_offset,
                    f"PySpark Window `.{call_name}()` uses a future-peeking end bound.",
                    "End the window frame at `Window.currentRow` (0) or `-1` (strictly past rows).",
                )
        elif call_name == "orderBy" and pyspark_window_aliases and _is_pyspark_window_chain(
            node, pyspark_window_aliases
        ):
            for arg in node.args:
                desc_time_col = _extract_descending_time_col(
                    arg, pyspark_func_aliases, pyspark_direct_funcs, pyspark_wildcard
                )
                if desc_time_col:
                    _emit(
                        "CL110",
                        Severity.ERROR,
                        node.lineno,
                        node.col_offset,
                        f"PySpark Window `.orderBy()` sorts `{desc_time_col}` descending, reversing causal `lag()`/preceding frames into the future.",
                        f"Sort chronologically ascending (`.orderBy('{desc_time_col}')`) with negative `rowsBetween` bounds.",
                    )

        # CL111: Non-causal merge_asof (pandas) or join_asof (Polars)
        if call_name == "merge_asof":
            dir_arg = next((kw.value for kw in node.keywords if kw.arg == "direction"), None)
            dval = _extract_string_constant(dir_arg) if dir_arg is not None else None
            if dval and dval.lower() in {"forward", "nearest"}:
                _emit(
                    "CL111",
                    Severity.ERROR,
                    node.lineno,
                    node.col_offset,
                    f"`merge_asof(..., direction='{dval}')` matches future timestamps into past rows.",
                    "Use `direction='backward'` (default) so each row only joins observations at or before its timestamp.",
                )
        elif call_name == "join_asof":
            strat_arg = next((kw.value for kw in node.keywords if kw.arg == "strategy"), None)
            sval = _extract_string_constant(strat_arg) if strat_arg is not None else None
            if sval and sval.lower() in {"forward", "nearest"}:
                _emit(
                    "CL111",
                    Severity.ERROR,
                    node.lineno,
                    node.col_offset,
                    f"Polars `.join_asof(..., strategy='{sval}')` matches future timestamps into past rows.",
                    "Use `strategy='backward'` (default) so each row only joins observations at or before its timestamp.",
                )

        # CL112: Two-sided .interpolate() (pandas/Polars) or Polars .interpolate_by()
        if call_name == "interpolate" and not _is_non_dataframe_interpolate(node):
            method_arg = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "method"), None)
            )
            mval = _extract_string_constant(method_arg) if method_arg is not None else None
            if mval is None or mval.lower() not in {"pad", "ffill"}:
                method_desc = f"method='{mval}'" if mval else "default linear method"
                _emit(
                    "CL112",
                    Severity.WARNING,
                    node.lineno,
                    node.col_offset,
                    f"Two-sided `.interpolate()` ({method_desc}) uses future observations to fill missing values.",
                    "Use causal forward-fill (`.ffill()` / `.forward_fill()`) or fit an imputer strictly on training data.",
                )
        elif call_name == "interpolate_by" and isinstance(node.func, ast.Attribute):
            _emit(
                "CL112",
                Severity.WARNING,
                node.lineno,
                node.col_offset,
                "Polars `.interpolate_by()` performs two-sided interpolation across future timestamps.",
                "Use `.forward_fill()` or causal point-in-time imputation instead.",
            )

        # CL108: Cross-language embedded SQL check inside Python calls
        if call_name in SQL_CALL_NAMES and node.args:
            sql_str: str | None = None
            sql_start_line = node.args[0].lineno
            first_arg = node.args[0]
            direct_str = _extract_string_constant(first_arg)
            if direct_str and SQL_SELECT_RE.search(direct_str):
                sql_str = direct_str
            elif isinstance(first_arg, ast.Name) and first_arg.id in sql_var_map:
                sql_str, sql_start_line = sql_var_map[first_arg.id]

            if sql_str and sql_start_line not in scanned_sql_lines:
                scanned_sql_lines.add(sql_start_line)
                sql_cfg = replace(cfg, dialect="spark") if _is_spark_sql_call(node, has_pyspark) else cfg
                embedded_diags = analyze_sql(
                    sql_str,
                    path=path,
                    config=sql_cfg,
                    line_offset=sql_start_line - 1,
                    rule_override_prefix="CL108",
                )
                for d in embedded_diags:
                    _emit(
                        "CL108",
                        d.severity,
                        d.line,
                        0,
                        f"[Embedded SQL / {d.rule_id}] {d.message}",
                        d.suggestion,
                        language="python+sql",
                    )

    return diagnostics
