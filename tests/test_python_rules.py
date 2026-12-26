"""Unit tests for Python AST & cross-language embedded SQL rules (CL101-CL108)."""

from __future__ import annotations

from chronolint.python_analyzer import analyze_python


def _rule_ids(code: str) -> set[str]:
    return {d.rule_id for d in analyze_python(code, path="pipeline.py")}


def test_cl101_cl102_cl103_pandas_future_leaks() -> None:
    code = """
import pandas as pd
df = pd.read_parquet("sensors.parquet")
df["temp"] = df["temp"].bfill()
df["future_feat"] = df["load"].shift(-6)
df["centered"] = df["load"].rolling(24, center=True).mean()
"""
    ids = _rule_ids(code)
    assert {"CL101", "CL102", "CL103"}.issubset(ids)


def test_cl102_allows_explicit_target_creation_assignment() -> None:
    code = """
import pandas as pd
df = pd.read_parquet("prices.parquet")
df["lag_24"] = df["price"].shift(24)
y_target = df["price"].shift(-24)
"""
    assert _rule_ids(code) == set()


def test_cl104_catches_scaler_fit_before_split_but_allows_post_split_and_pipeline() -> None:
    leaky = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
"""
    assert "CL104" in _rule_ids(leaky)

    safe = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
"""
    assert "CL104" not in _rule_ids(safe)


def test_cl105_global_fillna_mean_before_split() -> None:
    code = """
from sklearn.model_selection import train_test_split
df["val"] = df["val"].fillna(df["val"].mean())
X_train, X_test = train_test_split(df, test_size=0.2, shuffle=False)
"""
    assert "CL105" in _rule_ids(code)


def test_cl106_catches_random_kfold_on_temporal_module() -> None:
    code = """
import pandas as pd
from sklearn.model_selection import KFold

df["lag_24h"] = df["price"].shift(24)
cv = KFold(n_splits=5, shuffle=True)
"""
    assert "CL106" in _rule_ids(code)


def test_cl107_catches_target_inside_feature_columns() -> None:
    code = """
FEATURE_COLUMNS = ["hour", "wind_speed", "is_fraud"]
"""
    assert "CL107" in _rule_ids(code)


def test_cl108_cross_language_embedded_sql_detection() -> None:
    code = """
import duckdb

con = duckdb.connect()
df = con.execute('''
    SELECT
        ts,
        LEAD(price, 1) OVER (ORDER BY ts) AS next_price,
        AVG(price) OVER (PARTITION BY zone) AS zone_avg
    FROM prices
''').df()
"""
    diags = analyze_python(code, path="etl.py")
    cl108 = [d for d in diags if d.rule_id == "CL108"]
    assert len(cl108) == 2
    assert all(d.language == "python+sql" for d in cl108)


def test_inline_suppression_in_python() -> None:
    code = """
df["a"] = df["a"].bfill()  # chronolint: ignore[CL101]
"""
    assert _rule_ids(code) == set()
