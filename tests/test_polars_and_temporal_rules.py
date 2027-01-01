"""Unit tests for Polars, merge_asof/join_asof (CL111), and interpolate (CL112) rules."""

from __future__ import annotations

from chronolint.models import Severity
from chronolint.python_analyzer import analyze_python


def _rule_ids(code: str) -> set[str]:
    return {d.rule_id for d in analyze_python(code, path="pipeline.py")}


def test_cl101_catches_polars_backward_fill_and_fill_null_backward() -> None:
    code = """
import polars as pl

df = df.with_columns(
    pl.col("load").backward_fill(),
    pl.col("price").fill_null(strategy="backward"),
    pl.col("temp").fill_null(None, "backward"),
)
"""
    diags = [d for d in analyze_python(code, path="polars_etl.py") if d.rule_id == "CL101"]
    assert len(diags) == 3
    assert all(d.severity == Severity.ERROR for d in diags)


def test_cl101_allows_polars_causal_forward_fill_and_constants() -> None:
    code = """
import polars as pl

df = df.with_columns(
    pl.col("load").forward_fill(),
    pl.col("price").fill_null(strategy="forward"),
    pl.col("temp").fill_null(0.0),
)
"""
    assert _rule_ids(code) == set()


def test_cl102_catches_polars_negative_shift_and_exempts_targets() -> None:
    leaky = """
import polars as pl

df = df.with_columns(
    pl.col("price").shift(-1).alias("next_price"),
    pl.col("load").shift(n=-24).alias("future_load"),
)
"""
    diags = [d for d in analyze_python(leaky, path="polars_etl.py") if d.rule_id == "CL102"]
    assert len(diags) == 2

    safe = """
import polars as pl

df = df.with_columns(
    pl.col("price").shift(24).alias("lag_24"),
    pl.col("price").shift(-24).alias("y_target"),
    pl.col("price").shift(-24).cast(pl.Float64).alias("target_price"),
    label=pl.col("default_flag").shift(-1),
)
"""
    assert _rule_ids(safe) == set()


def test_cl105_catches_polars_global_fill_null_mean_before_split() -> None:
    code = """
import polars as pl

df = df.with_columns(pl.col("load").fill_null(pl.col("load").mean()))
X_train, X_test = train_test_split(df, test_size=0.2, shuffle=False)
"""
    assert "CL105" in _rule_ids(code)


def test_cl111_catches_non_causal_merge_asof_and_join_asof() -> None:
    code = """
import pandas as pd
import polars as pl

m1 = pd.merge_asof(trades, quotes, on="ts", direction="forward")
m2 = pd.merge_asof(trades, quotes, on="ts", direction="nearest")
p1 = pl_trades.join_asof(pl_quotes, on="ts", strategy="forward")
p2 = pl_trades.join_asof(pl_quotes, on="ts", strategy="nearest")
"""
    diags = [d for d in analyze_python(code, path="asof_join.py") if d.rule_id == "CL111"]
    assert len(diags) == 4
    assert all(d.severity == Severity.ERROR for d in diags)


def test_cl111_allows_causal_backward_asof_joins() -> None:
    code = """
import pandas as pd
import polars as pl

m_default = pd.merge_asof(trades, quotes, on="ts")
m_back = pd.merge_asof(trades, quotes, on="ts", direction="backward")
p_default = pl_trades.join_asof(pl_quotes, on="ts")
p_back = pl_trades.join_asof(pl_quotes, on="ts", strategy="backward")
"""
    assert _rule_ids(code) == set()


def test_cl112_catches_pandas_and_polars_two_sided_interpolate() -> None:
    code = """
import pandas as pd
import polars as pl

df["temp"] = df["temp"].interpolate()
df["load"] = df["load"].interpolate(method="time")
df["wind"] = df["wind"].interpolate("linear")
pl_df = pl_df.with_columns(
    pl.col("price").interpolate(),
    pl.col("solar").interpolate_by("timestamp"),
)
"""
    diags = [d for d in analyze_python(code, path="impute.py") if d.rule_id == "CL112"]
    assert len(diags) == 5
    assert all(d.severity == Severity.WARNING for d in diags)


def test_cl112_allows_causal_pad_ffill_and_ignores_pytorch_interpolate() -> None:
    code = """
import torch.nn.functional as F

df["temp"] = df["temp"].interpolate(method="ffill")
df["load"] = df["load"].interpolate("pad")
up = F.interpolate(feat_map, size=(224, 224), mode="bilinear", align_corners=False)
up2 = torch.nn.functional.interpolate(x, scale_factor=2.0)
blended = color.interpolate(a, b, 0.5)
"""
    assert _rule_ids(code) == set()


def test_cl111_and_cl112_respect_inline_ignore() -> None:
    code = """
m = pd.merge_asof(a, b, on="ts", direction="nearest")  # chronolint: ignore[CL111]
df["x"] = df["x"].interpolate(method="time")  # chronolint: ignore[CL112]
"""
    assert _rule_ids(code) == set()
