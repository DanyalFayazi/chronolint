# chronolint

[![PyPI](https://img.shields.io/pypi/v/chronolint.svg)](https://pypi.org/project/chronolint/)
[![CI](https://github.com/DanyalFayazi/chronolint/actions/workflows/ci.yml/badge.svg)](https://github.com/DanyalFayazi/chronolint/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Static analyzer for temporal and target data leakage across SQL (`dbt`, DuckDB, PostgreSQL, Snowflake, BigQuery, SparkSQL) and Python/PySpark ML pipelines.**

Standard linters (`ruff`, `flake8`, `SQLFluff`) check formatting and syntax, while silent time-series data leakage passes CI and ruins models in production. `chronolint` parses both **SQL ASTs** (via `sqlglot`, including dbt Jinja templates and CTE column lineage) and **Python ASTs** (including SQL queries embedded inside `duckdb.sql()`, `con.execute()`, `pd.read_sql()`, and `spark.sql()`) in milliseconds without executing your database or training code.

## Example Output

```bash
$ chronolint check ./sql ./src --target-cols price_eur_mwh
```

```text
sql/features.sql:14:1 CL002 (error): Unbounded window `AVG(price) OVER (PARTITION BY region)` lacks `ORDER BY` and aggregates future + past rows together.
  | AVG(price) OVER (PARTITION BY region) AS region_avg_price
  -> Fix: Add `ORDER BY <timestamp> ASC ROWS BETWEEN <N> PRECEDING AND 1 PRECEDING`.

src/train.py:29:12 CL101 (error): Backward fill `.bfill()` propagates future observations into past timestamps.
  | df["sensor_temp"] = df["sensor_temp"].bfill()
  -> Fix: Use `.ffill()` or fit an imputer strictly on training data after chronological splitting.

src/train.py:42:10 CL104 (error): Preprocessor `scaler.fit_transform()` is called at line 42 BEFORE train/test split at line 45.
  | X_scaled = scaler.fit_transform(X)
  -> Fix: Split data first and call `.fit_transform(X_train)` / `.transform(X_test)` or wrap inside `sklearn.pipeline.Pipeline`.

src/etl.py:18:1 CL108 (error): [Embedded SQL / CL001] Future lookahead function `LEAD(price, 1)` reads future rows.
  | LEAD(price, 1) OVER (ORDER BY ts) AS next_price
  -> Fix: Replace LEAD() with LAG() or move this column into a separate label-only table.

Found 4 issue(s) (4 error(s), 0 warning(s)) across 3 file(s) in 6.4 ms.
```

## Supported Rules

### SQL AST & CTE Lineage Rules (`sqlglot` + dbt Jinja)

| Rule | Severity | What it catches |
| :--- | :---: | :--- |
| `CL001` | `error` | Future lookahead `LEAD(...)` or negative-offset `LAG(col, -k)` |
| `CL002` | `error` | Unbounded windows (`OVER (PARTITION BY ...)` without `ORDER BY`) or frames containing `FOLLOWING` |
| `CL003` | `error` | Global scalar subqueries (`SELECT AVG/STDDEV(...) FROM ...`) without a correlated point-in-time `WHERE` bound |
| `CL004` | `warning` | Entity-key `JOIN` between time-varying tables lacking a temporal inequality (`<=`) or `ASOF JOIN` |
| `CL005` | `error` | Configured target/label columns (tracked through CTE aliases) used in derived feature expressions without a causal lag |
| `CL006` | `error` | `LAG()` or `PRECEDING` window frames under `ORDER BY <timestamp> DESC` (which silently reads future timestamps) |

### Python AST & Cross-Language Rules

| Rule | Severity | What it catches |
| :--- | :---: | :--- |
| `CL101` | `error` | Backward imputation: `.bfill()`, `.backfill()`, `.fillna(method="bfill" / "backfill")` |
| `CL102` | `error` | Negative `.shift(-k)` in feature engineering (explicit target creation like `y_target = ...` is allowed) |
| `CL103` | `error` | Centered rolling windows `.rolling(..., center=True)` |
| `CL104` | `error` | Preprocessor (`StandardScaler`, `SimpleImputer`, `TargetEncoder`, `PCA`, etc.) fitted before `train_test_split` in the same scope |
| `CL105` | `warning` | Full-DataFrame `.fillna(df.mean())` / `.median()` computed before splitting |
| `CL106` | `warning` | Random `KFold` / `StratifiedKFold`, shuffled `train_test_split`, or PySpark `.randomSplit()` in modules operating on temporal features |
| `CL107` | `error` | Target/label columns directly included inside `FEATURE_COLUMNS` / `feature_cols` lists |
| `CL108` | `error` | **Cross-language embedded SQL:** extracts SQL strings from `execute()`, `sql()`, `read_sql()`, and `query()` (auto-selecting SparkSQL dialect for `spark.sql()`) and runs `CL001-CL006` |
| `CL109` | `error` | **PySpark lookahead:** `pyspark.sql.functions.lead()` or negative-offset `lag()` outside explicit target/label creation |
| `CL110` | `error` | **PySpark Window frames:** `rowsBetween`/`rangeBetween` with positive end bounds or `Window.unboundedFollowing`, or `Window.orderBy()` sorting a time column descending |

## Validation Test Suite (40 Curated SQL + Python Cases)

Validated across 24 realistic leakage patterns (SQL windows, dbt models, CTE target aliases, reversed `ORDER BY DESC`, pandas future shifts, pre-split scaling, embedded SQL) and 16 clean causal baselines (`benchmarks/run_benchmark.py`):

| Metric | Result |
| :--- | :---: |
| Test Suite Pass Rate | **40 / 40 passing** (24 leaky caught, 0 false positives on 16 clean baselines) |
| Scan Speed | **~1.8 ms / file (~550 files/sec)** |

![Benchmark Results](docs/assets/benchmark_results.png)

## Installation & Usage

```bash
pip install chronolint
# or from source:
pip install -e ".[dev]"
```

### CLI Commands

```bash
# Scan a repository (supports DuckDB, Postgres, Snowflake, BigQuery, Spark, MySQL, T-SQL)
chronolint check ./sql ./src --dialect duckdb --target-cols price_eur_mwh,is_fraud

# Output machine-readable JSON or GitHub Code Scanning SARIF 2.1.0
chronolint check . --format json
chronolint check . --format sarif > chronolint.sarif

# List all rules
chronolint rules
```

### Configuration (`pyproject.toml`) & Inline Suppression

```toml
[tool.chronolint]
dialect = "postgres"
target_columns = ["price_eur_mwh", "default_flag"]
ignore = ["CL004"]
strict = false
```

Suppress intentional edge cases inline:

```sql
AVG(forecast_load) OVER (PARTITION BY delivery_date) -- chronolint: ignore[CL002]
```

```python
df["val"] = df["val"].bfill()  # chronolint: ignore[CL101]
```

### Pre-Commit & GitHub Actions Integration

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/DanyalFayazi/chronolint
    rev: v0.2.0
    hooks:
      - id: chronolint
```

```yaml
# GitHub Actions with native PR SARIF annotations
- run: pip install chronolint
- run: chronolint check ./sql ./src --format sarif > chronolint.sarif
- uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: chronolint.sarif
```

## Development

```bash
ruff check src tests benchmarks
pytest --cov=chronolint --cov-report=term-missing
python benchmarks/run_benchmark.py
python -m build && twine check dist/*
```
