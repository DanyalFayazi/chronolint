"""Empirical Precision/Recall/F1 & latency benchmark suite across 60 SQL, Python, PySpark, and Polars cases."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chronolint.config import ChronolintConfig
from chronolint.python_analyzer import analyze_python
from chronolint.sql_analyzer import analyze_sql

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    language: str  # "sql" | "python"
    category: str
    expected_leak: bool
    expected_rule: str | None
    code: str


BENCHMARK_CASES: list[BenchmarkCase] = [
    # --- SQL LEAKY CASES (12) ---
    BenchmarkCase("sql_01", "sql", "SQL Lookahead", True, "CL001", "SELECT ts, LEAD(demand, 1) OVER (ORDER BY ts) AS f FROM grid"),
    BenchmarkCase("sql_02", "sql", "SQL Lookahead", True, "CL001", "SELECT ts, LAG(price, -24) OVER (ORDER BY ts) AS f FROM grid"),
    BenchmarkCase("sql_03", "sql", "SQL Lookahead", True, "CL001", "SELECT id, LEAD(status, 2) OVER (PARTITION BY id ORDER BY ts) AS nxt FROM events"),
    BenchmarkCase("sql_04", "sql", "SQL Window", True, "CL002", "SELECT region, AVG(price) OVER (PARTITION BY region) AS avg_p FROM prices"),
    BenchmarkCase("sql_05", "sql", "SQL Window", True, "CL002", "SELECT ts, SUM(vol) OVER (ORDER BY ts ROWS BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS s FROM trades"),
    BenchmarkCase("sql_06", "sql", "SQL Window", True, "CL002", "SELECT ts, STDDEV(temp) OVER () AS std_t FROM sensors"),
    BenchmarkCase("sql_07", "sql", "SQL Window", True, "CL002", "SELECT ts, MAX(load) OVER (ORDER BY ts ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS m FROM grid"),
    BenchmarkCase("sql_08", "sql", "SQL Global Subquery", True, "CL003", "SELECT ts, load / (SELECT AVG(load) FROM grid) AS norm_load FROM grid"),
    BenchmarkCase("sql_09", "sql", "SQL Global Subquery", True, "CL003", "SELECT ts, price - (SELECT MIN(price) FROM market) AS shifted FROM market"),
    BenchmarkCase("sql_10", "sql", "SQL Non-Causal Join", True, "CL004", "SELECT a.customer_id, a.event_ts, b.balance FROM tx a JOIN account_state b ON a.customer_id = b.customer_id"),
    BenchmarkCase("sql_11", "sql", "SQL Target Lineage", True, "CL005", "WITH c AS (SELECT ts, is_fraud AS f_flag, amt FROM tx) SELECT ts, f_flag * amt AS risk_feat FROM c"),
    BenchmarkCase("sql_12", "sql", "SQL Reversed Order", True, "CL006", "SELECT event_time, LAG(price, 1) OVER (ORDER BY event_time DESC) AS rev_lag FROM market"),
    # --- SQL CLEAN CASES (8) ---
    BenchmarkCase("sql_c1", "sql", "SQL Clean", False, None, "SELECT ts, LAG(price, 24) OVER (ORDER BY ts ASC) AS p24 FROM market"),
    BenchmarkCase("sql_c2", "sql", "SQL Clean", False, None, "SELECT ts, AVG(price) OVER (ORDER BY ts ROWS BETWEEN 47 PRECEDING AND 24 PRECEDING) AS rmean FROM market"),
    BenchmarkCase("sql_c3", "sql", "SQL Clean", False, None, "SELECT a.customer_id, a.event_ts, b.balance FROM tx a JOIN account_state b ON a.customer_id = b.customer_id AND b.updated_at <= a.event_ts"),
    BenchmarkCase("sql_c4", "sql", "SQL Clean", False, None, "SELECT a.ts, b.temp FROM grid a JOIN weather b ON a.ts = b.ts"),
    BenchmarkCase("sql_c5", "sql", "SQL Clean", False, None, "SELECT a.ts, h.is_holiday FROM grid a LEFT JOIN dim_holidays h ON a.day_id = h.day_id"),
    BenchmarkCase("sql_c6", "sql", "SQL Clean", False, None, "SELECT t1.ts, (SELECT AVG(t2.val) FROM s t2 WHERE t2.ts < t1.ts) AS hist_avg FROM s t1"),
    BenchmarkCase("sql_c7", "sql", "SQL Clean", False, None, "{{ config(materialized='view') }} SELECT ts, LAG(load, 48) OVER (ORDER BY ts) AS l48 FROM {{ ref('stg_grid') }}"),
    BenchmarkCase("sql_c8", "sql", "SQL Clean", False, None, "SELECT ts, is_fraud, LAG(is_fraud, 1) OVER (ORDER BY ts) AS prev_fraud FROM tx"),
    # --- PYTHON LEAKY CASES (12) ---
    BenchmarkCase("py_01", "python", "Python Future Ops", True, "CL101", "df['x'] = df['x'].bfill()"),
    BenchmarkCase("py_02", "python", "Python Future Ops", True, "CL101", "df['x'] = df['x'].fillna(method='backfill')"),
    BenchmarkCase("py_03", "python", "Python Future Ops", True, "CL102", "df['f'] = df['price'].shift(-12)"),
    BenchmarkCase("py_04", "python", "Python Future Ops", True, "CL103", "df['r'] = df['temp'].rolling(24, center=True).mean()"),
    BenchmarkCase("py_05", "python", "Python Pre-Split Fit", True, "CL104", "s = StandardScaler()\nXs = s.fit_transform(X)\nX_tr, X_te = train_test_split(Xs, test_size=0.2)"),
    BenchmarkCase("py_06", "python", "Python Pre-Split Fit", True, "CL104", "X2 = SimpleImputer().fit_transform(X)\nX_tr, X_te = train_test_split(X2)"),
    BenchmarkCase("py_07", "python", "Python Pre-Split Fit", True, "CL104", "p = PCA(n_components=5)\nXp = p.fit_transform(X)\ntrain_df = df.iloc[:1000]"),
    BenchmarkCase("py_08", "python", "Python Pre-Split Stat", True, "CL105", "df['v'] = df['v'].fillna(df['v'].mean())\nX_tr, X_te = train_test_split(df, shuffle=False)"),
    BenchmarkCase("py_09", "python", "Python Temporal CV", True, "CL106", "df['lag_24'] = df['p'].shift(24)\ncv = KFold(n_splits=5, shuffle=True)"),
    BenchmarkCase("py_10", "python", "Python Temporal CV", True, "CL106", "df['timestamp'] = pd.date_range('2025-01-01', periods=10)\nX_tr, X_te = train_test_split(df, test_size=0.2)"),
    BenchmarkCase("py_11", "python", "Python Target Leak", True, "CL107", "FEATURE_COLUMNS = ['hour', 'temp', 'is_churned']"),
    BenchmarkCase("py_12", "python", "Python Embedded SQL", True, "CL108", "con.execute('SELECT ts, LEAD(price, 1) OVER (ORDER BY ts) FROM p')"),
    # --- PYTHON CLEAN CASES (8) ---
    BenchmarkCase("py_c1", "python", "Python Clean", False, None, "df['x'] = df['x'].ffill()"),
    BenchmarkCase("py_c2", "python", "Python Clean", False, None, "df['lag_24'] = df['price'].shift(24)"),
    BenchmarkCase("py_c3", "python", "Python Clean", False, None, "y_target = df['price'].shift(-24)"),
    BenchmarkCase("py_c4", "python", "Python Clean", False, None, "df['r'] = df['temp'].rolling(24, center=False).mean().shift(1)"),
    BenchmarkCase("py_c5", "python", "Python Clean", False, None, "X_tr, X_te = train_test_split(X, test_size=0.2, shuffle=False)\ns = StandardScaler()\nX_tr = s.fit_transform(X_tr)"),
    BenchmarkCase("py_c6", "python", "Python Clean", False, None, "pipe = Pipeline([('scaler', StandardScaler()), ('clf', Ridge())])\npipe.fit(X_tr, y_tr)"),
    BenchmarkCase("py_c7", "python", "Python Clean", False, None, "df['timestamp'] = pd.date_range('2025-01-01', periods=10)\ncv = TimeSeriesSplit(n_splits=5)"),
    BenchmarkCase("py_c8", "python", "Python Clean", False, None, "con.execute('SELECT ts, LAG(price, 24) OVER (ORDER BY ts) FROM p')"),
    # --- PYSPARK & SPARKSQL LEAKY CASES (5) ---
    BenchmarkCase("spark_01", "python", "PySpark / SparkSQL", True, "CL109", "from pyspark.sql import Window, functions as F\nw = Window.partitionBy('z').orderBy('ts')\ndf = df.withColumn('nxt', F.lead('price', 1).over(w))"),
    BenchmarkCase("spark_02", "python", "PySpark / SparkSQL", True, "CL109", "from pyspark.sql import functions as F\ndf = df.withColumn('f', F.lag('load', -2).over(w))"),
    BenchmarkCase("spark_03", "python", "PySpark / SparkSQL", True, "CL110", "from pyspark.sql.window import Window\nw = Window.partitionBy('id').orderBy('event_time').rowsBetween(-24, 1)"),
    BenchmarkCase("spark_04", "python", "PySpark / SparkSQL", True, "CL110", "from pyspark.sql import functions as F\nfrom pyspark.sql.window import Window\nw = Window.partitionBy('id').orderBy(F.desc('timestamp'))"),
    BenchmarkCase("spark_05", "python", "PySpark / SparkSQL", True, "CL108", "df = spark.sql('SELECT `ts`, LEAD(`price`, 1) OVER (ORDER BY `ts`) AS p FROM grid DISTRIBUTE BY `zone`')"),
    # --- POLARS LEAKY CASES (3) ---
    BenchmarkCase("polars_01", "python", "Polars Future Ops", True, "CL101", "import polars as pl\ndf = df.with_columns(pl.col('load').backward_fill())"),
    BenchmarkCase("polars_02", "python", "Polars Future Ops", True, "CL101", "import polars as pl\ndf = df.with_columns(pl.col('price').fill_null(strategy='backward'))"),
    BenchmarkCase("polars_03", "python", "Polars Future Ops", True, "CL102", "import polars as pl\ndf = df.with_columns(pl.col('price').shift(-24).alias('future_price'))"),
    # --- ASOF & INTERPOLATE LEAKY CASES (4) ---
    BenchmarkCase("asof_01", "python", "Asof & Interpolate", True, "CL111", "m = pd.merge_asof(trades, quotes, on='ts', direction='forward')"),
    BenchmarkCase("asof_02", "python", "Asof & Interpolate", True, "CL111", "m = pl_trades.join_asof(pl_quotes, on='ts', strategy='nearest')"),
    BenchmarkCase("interp_01", "python", "Asof & Interpolate", True, "CL112", "df['temp'] = df['temp'].interpolate(method='time')"),
    BenchmarkCase("interp_02", "python", "Asof & Interpolate", True, "CL112", "df = df.with_columns(pl.col('solar').interpolate_by('timestamp'))"),
    # --- PYSPARK, POLARS, ASOF & INTERPOLATE CLEAN CASES (8) ---
    BenchmarkCase("spark_c1", "python", "Spark / Polars Clean", False, None, "from pyspark.sql import Window, functions as F\nw = Window.partitionBy('z').orderBy('ts').rowsBetween(-24, -1)\ndf = df.withColumn('lag24', F.lag('price', 24).over(w))"),
    BenchmarkCase("spark_c2", "python", "Spark / Polars Clean", False, None, "from pyspark.sql import Window, functions as F\nw = Window.partitionBy('z').orderBy('ts')\ndf = df.withColumn('target', F.lead('price', 24).over(w))"),
    BenchmarkCase("spark_c3", "python", "Spark / Polars Clean", False, None, "df = spark.sql('SELECT `ts`, LAG(`price`, 24) OVER (ORDER BY `ts`) AS l24 FROM grid')"),
    BenchmarkCase("polars_c1", "python", "Spark / Polars Clean", False, None, "import polars as pl\ndf = df.with_columns(pl.col('load').forward_fill(), pl.col('price').fill_null(strategy='forward'))"),
    BenchmarkCase("polars_c2", "python", "Spark / Polars Clean", False, None, "import polars as pl\ndf = df.with_columns(pl.col('price').shift(24).alias('lag_24'), pl.col('price').shift(-24).alias('y_target'))"),
    BenchmarkCase("asof_c1", "python", "Spark / Polars Clean", False, None, "m = pd.merge_asof(trades, quotes, on='ts', direction='backward')"),
    BenchmarkCase("asof_c2", "python", "Spark / Polars Clean", False, None, "m = pl_trades.join_asof(pl_quotes, on='ts', strategy='backward')"),
    BenchmarkCase("interp_c1", "python", "Spark / Polars Clean", False, None, "import torch.nn.functional as F\nup = F.interpolate(feat_map, size=(224, 224), mode='bilinear')\ndf['x'] = df['x'].interpolate(method='ffill')"),
]


def run_benchmark() -> dict:
    cfg = ChronolintConfig()
    tp = fp = tn = fn = 0
    per_cat: dict[str, dict[str, int]] = {}
    t0 = time.perf_counter()

    for case in BENCHMARK_CASES:
        diags = (
            analyze_sql(case.code, path=f"{case.case_id}.sql", config=cfg)
            if case.language == "sql"
            else analyze_python(case.code, path=f"{case.case_id}.py", config=cfg)
        )
        found_ids = {d.rule_id for d in diags}
        predicted_leak = len(found_ids) > 0

        if case.expected_leak:
            hit = case.expected_rule in found_ids if case.expected_rule else predicted_leak
            if hit:
                tp += 1
            else:
                fn += 1
        else:
            if not predicted_leak:
                tn += 1
            else:
                fp += 1

        bucket = per_cat.setdefault(case.category, {"total": 0, "correct": 0})
        bucket["total"] += 1
        if (case.expected_leak and (case.expected_rule in found_ids)) or (
            not case.expected_leak and not predicted_leak
        ):
            bucket["correct"] += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    summary = {
        "total_cases": len(BENCHMARK_CASES),
        "leaky_cases": tp + fn,
        "clean_cases": tn + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision_pct": round(100.0 * precision, 2),
        "recall_pct": round(100.0 * recall, 2),
        "f1_pct": round(100.0 * f1, 2),
        "total_scan_ms": round(elapsed_ms, 2),
        "avg_ms_per_file": round(elapsed_ms / len(BENCHMARK_CASES), 2),
        "throughput_files_per_sec": round(len(BENCHMARK_CASES) / (elapsed_ms / 1000.0), 1),
        "category_accuracy": per_cat,
    }

    # Render benchmark chart in docs/assets/
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)

    metric_names = ["Precision", "Recall", "F1 Score"]
    metric_vals = [summary["precision_pct"], summary["recall_pct"], summary["f1_pct"]]
    bars = ax1.bar(metric_names, metric_vals, color=["#2563eb", "#0ea5e9", "#16a34a"], width=0.5)
    for b, v in zip(bars, metric_vals, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Score (%)")
    ax1.set_title(
        f"Detection Accuracy ({len(BENCHMARK_CASES)}-Case Validation Suite)\nTP={tp} | TN={tn} | FP={fp} | FN={fn}",
        fontweight="bold",
        fontsize=10.5,
    )

    cats = list(per_cat.keys())
    accs = [100.0 * per_cat[c]["correct"] / per_cat[c]["total"] for c in cats]
    y_pos = np.arange(len(cats))
    ax2.barh(y_pos, accs, color="#3b82f6", height=0.58)
    for idx, (c, a) in enumerate(zip(cats, accs, strict=True)):
        ax2.text(a + 1.2, idx, f"{per_cat[c]['correct']}/{per_cat[c]['total']} ({a:.0f}%)", va="center", fontsize=8.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cats, fontsize=8.8)
    ax2.set_xlim(0, 126)
    ax2.set_xlabel("Pass Rate (%)")
    ax2.set_title(
        f"Per-Category Pass Rate ({summary['avg_ms_per_file']:.2f} ms/file | {summary['throughput_files_per_sec']:.0f} files/s)",
        fontweight="bold",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "benchmark_results.png")
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
