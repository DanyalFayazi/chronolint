# chronolint

[![PyPI](https://img.shields.io/pypi/v/chronolint.svg)](https://pypi.org/project/chronolint/)
[![CI](https://github.com/DanyalFayazi/chronolint/actions/workflows/ci.yml/badge.svg)](https://github.com/DanyalFayazi/chronolint/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Fast static analyzer for temporal and target data leakage in SQL (`dbt`, DuckDB, PostgreSQL, Snowflake, BigQuery, SparkSQL) and Python/PySpark ML pipelines.**

`chronolint` parses SQL ASTs (via `sqlglot`, including dbt Jinja templates and CTE lineage) and Python ASTs (pandas, scikit-learn, PySpark, and embedded SQL) in milliseconds—without executing your database or training code.

## Quickstart

Install from PyPI and scan your current project with zero configuration:

```bash
pip install chronolint
chronolint check .
```

Example output:

```text
sql/features.sql:14:1 CL002 (error): Unbounded window `AVG(price) OVER (PARTITION BY region)` lacks `ORDER BY` and aggregates future + past rows together.
  -> Fix: Add `ORDER BY <timestamp> ASC ROWS BETWEEN <N> PRECEDING AND 1 PRECEDING`.

src/train.py:29:12 CL101 (error): Backward fill `.bfill()` propagates future observations into past timestamps.
  -> Fix: Use `.ffill()` or fit an imputer strictly on training data after chronological splitting.

src/spark_job.py:18:22 CL109 (error): PySpark `lead()` reads future rows into the current feature row.
  -> Fix: Replace `lead()` with strictly causal `lag()` or isolate future targets outside feature tables.

Found 3 issue(s) (3 error(s), 0 warning(s)) across 3 file(s) in 5.2 ms.
```

## Common Usage

```bash
# Scan specific folders or files
chronolint check ./sql ./src

# Choose a SQL dialect (duckdb, postgres, snowflake, bigquery, spark, mysql, tsql)
chronolint check ./models --dialect spark

# Track custom target/label columns for leakage
chronolint check . --target-cols price_eur_mwh,is_fraud

# List all 16 built-in rules
chronolint rules
```

You can also call `chronolint` directly from Python:

```python
from chronolint import scan_paths

result = scan_paths(["./sql", "./src"])
for diag in result.diagnostics:
    print(diag.path, diag.line, diag.rule_id, diag.message)
```

## Supported Rules

### SQL AST & CTE Lineage (`CL001`–`CL006`)

| Rule | Severity | What it catches |
| :--- | :---: | :--- |
| `CL001` | `error` | Future lookahead `LEAD(...)` or negative-offset `LAG(col, -k)` |
| `CL002` | `error` | Unbounded windows (`OVER (PARTITION BY ...)` without `ORDER BY`) or frames containing `FOLLOWING` |
| `CL003` | `error` | Global scalar subqueries (`SELECT AVG/STDDEV(...) FROM ...`) without a point-in-time `WHERE` bound |
| `CL004` | `warning` | Entity-key `JOIN` between time-varying tables lacking a temporal inequality (`<=`) or `ASOF JOIN` |
| `CL005` | `error` | Configured target/label columns (including CTE aliases) used in derived features without a causal lag |
| `CL006` | `error` | `LAG()` or `PRECEDING` frames under `ORDER BY <timestamp> DESC` (silently reads future rows) |

### Python, PySpark & Cross-Language (`CL101`–`CL110`)

| Rule | Severity | What it catches |
| :--- | :---: | :--- |
| `CL101` | `error` | Backward fill imputation: `.bfill()`, `.backfill()`, `.fillna(method="bfill" / "backfill")` |
| `CL102` | `error` | Negative `.shift(-k)` in feature code (explicit target assignments like `y_target = ...` are allowed) |
| `CL103` | `error` | Centered rolling windows `.rolling(..., center=True)` |
| `CL104` | `error` | Preprocessor (`StandardScaler`, `SimpleImputer`, `TargetEncoder`, `PCA`, etc.) fitted before splitting |
| `CL105` | `warning` | Full-DataFrame `.fillna(df.mean())` / `.median()` computed before splitting |
| `CL106` | `warning` | Random `KFold` / `StratifiedKFold`, shuffled `train_test_split`, or PySpark `.randomSplit()` on time series |
| `CL107` | `error` | Target/label columns listed directly inside `FEATURE_COLUMNS` / `feature_cols` |
| `CL108` | `error` | **Embedded SQL:** checks SQL inside `execute()`, `sql()`, `read_sql()`, and `query()` (auto-uses SparkSQL for `spark.sql()`) |
| `CL109` | `error` | **PySpark lookahead:** `F.lead()` or negative-offset `F.lag()` outside explicit target `.withColumn()` |
| `CL110` | `error` | **PySpark Window frames:** future `rowsBetween`/`rangeBetween` bounds, `unboundedFollowing`, or descending time `orderBy()` |

## Validation Test Suite

Validated across 40 curated SQL + Python cases (24 realistic leakage patterns and 16 clean causal baselines in `benchmarks/run_benchmark.py`), plus 30 unit tests covering SQL, dbt Jinja, pandas/scikit-learn, PySpark, and SparkSQL:

| Metric | Result |
| :--- | :---: |
| Curated Validation Suite | **40 / 40 passing** (24 leaky caught, 0 false positives on 16 clean baselines) |
| Scan Speed | **~1.8 ms / file (~550 files/sec)** |

![Benchmark Results](docs/assets/benchmark_results.png)

## Configuration & CI (Optional)

### `pyproject.toml`

```toml
[tool.chronolint]
dialect = "postgres"
target_columns = ["price_eur_mwh", "default_flag"]
ignore = ["CL004"]
strict = false
```

### Inline Suppression

```sql
AVG(forecast_load) OVER (PARTITION BY delivery_date) -- chronolint: ignore[CL002]
```

```python
df["val"] = df["val"].bfill()  # chronolint: ignore[CL101]
```

### JSON / SARIF, Pre-Commit & GitHub Actions

```bash
chronolint check . --format json
chronolint check . --format sarif > chronolint.sarif
```

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/DanyalFayazi/chronolint
    rev: v0.2.0
    hooks:
      - id: chronolint
```

```yaml
# GitHub Actions with PR annotations
- run: pip install chronolint
- run: chronolint check ./sql ./src --format sarif > chronolint.sarif
- uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: chronolint.sarif
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests benchmarks
pytest --cov=chronolint --cov-report=term-missing
python benchmarks/run_benchmark.py
```
