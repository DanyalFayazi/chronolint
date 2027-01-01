"""Data models, rule registry, and diagnostic definitions for chronolint."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    title: str
    language: str  # "sql" | "python"
    default_severity: Severity
    description: str


@dataclass(frozen=True)
class Diagnostic:
    rule_id: str
    severity: Severity
    path: str
    line: int
    col: int
    message: str
    suggestion: str
    language: str
    snippet: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


RULES: dict[str, RuleSpec] = {
    # SQL AST & Lineage Rules
    "CL001": RuleSpec(
        rule_id="CL001",
        title="SQL future lookahead function",
        language="sql",
        default_severity=Severity.ERROR,
        description="Detects LEAD() or LAG() with a negative offset, which reads future rows directly.",
    ),
    "CL002": RuleSpec(
        rule_id="CL002",
        title="SQL unbounded or future-peeking window frame",
        language="sql",
        default_severity=Severity.ERROR,
        description="Detects window aggregations lacking ORDER BY or using FOLLOWING frames that leak future rows.",
    ),
    "CL003": RuleSpec(
        rule_id="CL003",
        title="SQL global scalar aggregation without temporal filter",
        language="sql",
        default_severity=Severity.ERROR,
        description="Detects scalar subqueries (e.g. SELECT AVG/STDDEV) computing full-table stats across future and past.",
    ),
    "CL004": RuleSpec(
        rule_id="CL004",
        title="SQL temporal join missing point-in-time bound",
        language="sql",
        default_severity=Severity.WARNING,
        description="Detects entity-key joins between time-varying tables without an ASOF or <= temporal inequality.",
    ),
    "CL005": RuleSpec(
        rule_id="CL005",
        title="SQL target/label column leaked into feature expression",
        language="sql",
        default_severity=Severity.ERROR,
        description="Detects configured target/label columns (including through CTE aliases) used in feature expressions without a causal lag.",
    ),
    "CL006": RuleSpec(
        rule_id="CL006",
        title="SQL descending time order reverses causal window",
        language="sql",
        default_severity=Severity.ERROR,
        description="Detects LAG() or PRECEDING frames under ORDER BY <time> DESC, which silently reads future timestamps.",
    ),
    # Python AST & Cross-Language Rules
    "CL101": RuleSpec(
        rule_id="CL101",
        title="Python backward fill imputation leaks future values",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects .bfill(), .backfill(), .fillna(method='bfill'/'backfill'), or Polars .backward_fill() / .fill_null(strategy='backward') on time-ordered data.",
    ),
    "CL102": RuleSpec(
        rule_id="CL102",
        title="Python negative shift reads future rows",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects .shift(-k) with k > 0 (pandas and Polars) inside feature engineering code.",
    ),
    "CL103": RuleSpec(
        rule_id="CL103",
        title="Python centered rolling window leaks future observations",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects .rolling(..., center=True), which includes future timestamps in the window.",
    ),
    "CL104": RuleSpec(
        rule_id="CL104",
        title="Python preprocessing fit/fit_transform before train-test split",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects scalers, imputers, encoders, or PCA fitted before train_test_split in the same scope.",
    ),
    "CL105": RuleSpec(
        rule_id="CL105",
        title="Python global DataFrame statistic used before split",
        language="python",
        default_severity=Severity.WARNING,
        description="Detects full-DataFrame .fillna(df.mean()) or Polars .fill_null(pl.col(...).mean()) computed before splitting.",
    ),
    "CL106": RuleSpec(
        rule_id="CL106",
        title="Python random split or KFold on temporal dataset",
        language="python",
        default_severity=Severity.WARNING,
        description="Detects KFold / StratifiedKFold or shuffled train_test_split in modules operating on time-series features.",
    ),
    "CL107": RuleSpec(
        rule_id="CL107",
        title="Python target/label column inside feature list",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects known target/label column names listed inside FEATURE_COLUMNS / feature_cols definitions.",
    ),
    "CL108": RuleSpec(
        rule_id="CL108",
        title="Python embedded SQL temporal leakage",
        language="python",
        default_severity=Severity.ERROR,
        description="Cross-language check: runs SQL AST rules on queries embedded in duckdb.sql(), execute(), pd.read_sql(), or spark.sql().",
    ),
    "CL109": RuleSpec(
        rule_id="CL109",
        title="PySpark future lookahead function (lead or negative lag)",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects pyspark.sql.functions lead() or lag() with a negative offset, which reads future rows.",
    ),
    "CL110": RuleSpec(
        rule_id="CL110",
        title="PySpark Window frame leaks future rows or reverses causal order",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects PySpark Window specs with positive rowsBetween/rangeBetween end bounds, unboundedFollowing, or descending time orderBy.",
    ),
    "CL111": RuleSpec(
        rule_id="CL111",
        title="Non-causal merge_asof or join_asof matches future rows",
        language="python",
        default_severity=Severity.ERROR,
        description="Detects pandas merge_asof(direction='forward'|'nearest') and Polars join_asof(strategy='forward'|'nearest'), which match future timestamps.",
    ),
    "CL112": RuleSpec(
        rule_id="CL112",
        title="Two-sided interpolation leaks future observations",
        language="python",
        default_severity=Severity.WARNING,
        description="Detects pandas/Polars .interpolate() (except method='pad'/'ffill') and Polars .interpolate_by(), which use future points to fill gaps.",
    ),
}
