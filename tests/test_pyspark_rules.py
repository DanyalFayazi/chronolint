"""Unit tests for PySpark DataFrame, Window, and SparkSQL rules (CL106, CL108-CL110)."""

from __future__ import annotations

from pathlib import Path

from chronolint.cli import main
from chronolint.python_analyzer import analyze_python


def _rule_ids(code: str) -> set[str]:
    return {d.rule_id for d in analyze_python(code, path="spark_job.py")}


def test_cl109_catches_pyspark_lead_and_negative_lag() -> None:
    code = """
from pyspark.sql import Window, functions as F

w = Window.partitionBy("zone").orderBy("timestamp")
df = (
    df.withColumn("next_price", F.lead("price", 1).over(w))
      .withColumn("neg_lag", F.lag("price", -2).over(w))
      .withColumn("kw_neg_lag", F.lag("price", offset=-3).over(w))
)
"""
    diags = [d for d in analyze_python(code, path="spark_job.py") if d.rule_id == "CL109"]
    assert len(diags) == 3


def test_cl109_handles_direct_and_aliased_imports_without_false_positives() -> None:
    direct = """
from pyspark.sql.functions import lead as spark_lead, lag
df = df.withColumn("feat_a", spark_lead("load", 1).over(w))
df = df.withColumn("feat_b", lag("load", 24).over(w))
"""
    diags = analyze_python(direct, path="spark_job.py")
    assert [d.rule_id for d in diags] == ["CL109"]

    non_spark = """
def lead(x, k):
    return x + k

val = lead(10, 1)
"""
    assert _rule_ids(non_spark) == set()


def test_cl109_allows_explicit_target_creation_in_withcolumn() -> None:
    code = """
from pyspark.sql import Window, functions as F

w = Window.partitionBy("zone").orderBy("timestamp")
df = df.withColumn("target", F.lead("price", 24).over(w))
df = df.withColumn("lag_24", F.lag("price", 24).over(w))
"""
    assert _rule_ids(code) == set()


def test_cl110_catches_future_window_frames_and_unbounded_following() -> None:
    code = """
from pyspark.sql.window import Window

w_pos = Window.partitionBy("meter_id").orderBy("event_time").rowsBetween(-24, 1)
w_unb = Window.partitionBy("meter_id").orderBy("event_time").rangeBetween(-3600, Window.unboundedFollowing)
"""
    diags = [d for d in analyze_python(code, path="spark_job.py") if d.rule_id == "CL110"]
    assert len(diags) == 2


def test_cl110_allows_causal_window_frames() -> None:
    code = """
from pyspark.sql.window import Window

w_strict = Window.partitionBy("meter_id").orderBy("event_time").rowsBetween(-24, -1)
w_curr = Window.partitionBy("meter_id").orderBy("event_time").rowsBetween(Window.unboundedPreceding, Window.currentRow)
w_zero = Window.partitionBy("meter_id").orderBy("event_time").rangeBetween(-86400, 0)
"""
    assert _rule_ids(code) == set()


def test_cl110_catches_descending_time_order_on_pyspark_window() -> None:
    code = """
from pyspark.sql import functions as F
from pyspark.sql.window import Window as W

w1 = W.partitionBy("user_id").orderBy(F.desc("timestamp"))
w2 = W.partitionBy("user_id").orderBy(F.col("event_dt").desc())
w_safe = W.partitionBy("user_id").orderBy(F.desc("amount"))
"""
    diags = [d for d in analyze_python(code, path="spark_job.py") if d.rule_id == "CL110"]
    assert len(diags) == 2


def test_pyspark_rules_respect_inline_ignore() -> None:
    code = """
from pyspark.sql import Window, functions as F

w = Window.partitionBy("zone").orderBy("ts").rowsBetween(-12, 1)  # chronolint: ignore[CL110]
df = df.withColumn("f", F.lead("price", 1).over(w))  # chronolint: ignore[CL109]
"""
    assert _rule_ids(code) == set()


def test_cl106_catches_pyspark_randomsplit_only_in_temporal_module() -> None:
    temporal = """
from pyspark.sql import Window, functions as F

w = Window.partitionBy("zone").orderBy("event_time").rowsBetween(-24, -1)
df = df.withColumn("rolling_avg", F.avg("load").over(w))
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
"""
    assert "CL106" in _rule_ids(temporal)

    static_tabular = """
from pyspark.sql import SparkSession

df = spark.table("customers_snapshot")
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
"""
    assert "CL106" not in _rule_ids(static_tabular)


def test_cl108_auto_selects_sparksql_dialect_in_spark_sql() -> None:
    leaky = """
df = spark.sql('''
    SELECT
        `event_ts`,
        `zone`,
        LEAD(`price_eur`, 1) OVER (PARTITION BY `zone` ORDER BY `event_ts`) AS next_price,
        AVG(`price_eur`) OVER (PARTITION BY `zone`) AS global_zone_avg
    FROM grid_prices
    DISTRIBUTE BY `zone`
    SORT BY `event_ts`
''')
"""
    diags = [d for d in analyze_python(leaky, path="spark_etl.py") if d.rule_id == "CL108"]
    assert len(diags) == 2
    assert all(d.language == "python+sql" for d in diags)

    safe = """
df = spark.sql('''
    SELECT
        `event_ts`,
        LAG(`price_eur`, 24) OVER (PARTITION BY `zone` ORDER BY `event_ts`) AS lag_24h,
        AVG(`price_eur`) OVER (
            PARTITION BY `zone`
            ORDER BY `event_ts`
            ROWS BETWEEN 47 PRECEDING AND 24 PRECEDING
        ) AS past_day_avg
    FROM grid_prices
''')
"""
    assert _rule_ids(safe) == set()


def test_cli_check_handles_sparksql_file_with_spark_dialect(tmp_path: Path, capsys) -> None:
    spark_sql = tmp_path / "features.sql"
    spark_sql.write_text(
        "SELECT `ts`, LEAD(`price`, 1) OVER (ORDER BY `ts`) AS p FROM prices DISTRIBUTE BY `zone`;\n",
        encoding="utf-8",
    )
    rc = main(["check", str(spark_sql), "--dialect", "spark", "--no-color"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "CL001" in out

