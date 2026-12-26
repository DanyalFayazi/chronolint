"""Unit tests for SQL AST & CTE lineage temporal leakage rules (CL001-CL006) + dbt Jinja."""

from __future__ import annotations

from chronolint.config import ChronolintConfig
from chronolint.sql_analyzer import analyze_sql


def _rule_ids(sql: str, cfg: ChronolintConfig | None = None) -> set[str]:
    return {d.rule_id for d in analyze_sql(sql, path="test.sql", config=cfg)}


def test_cl001_catches_lead_and_negative_lag() -> None:
    sql = """
    SELECT
        ts,
        LEAD(price, 1) OVER (ORDER BY ts) AS next_price,
        LAG(price, -2) OVER (ORDER BY ts) AS bad_lag
    FROM market_prices
    """
    diags = analyze_sql(sql, path="lead.sql")
    cl001 = [d for d in diags if d.rule_id == "CL001"]
    assert len(cl001) == 2


def test_cl002_catches_unbounded_window_and_following_frame() -> None:
    sql = """
    SELECT
        region,
        ts,
        AVG(price) OVER (PARTITION BY region) AS global_avg_price,
        AVG(price) OVER (ORDER BY ts ROWS BETWEEN 12 PRECEDING AND 12 FOLLOWING) AS centered_avg
    FROM grid_prices
    """
    diags = analyze_sql(sql, path="window.sql")
    assert len([d for d in diags if d.rule_id == "CL002"]) == 2


def test_cl002_allows_causal_preceding_window() -> None:
    sql = """
    SELECT
        ts,
        LAG(price, 24) OVER (ORDER BY ts) AS price_lag_24h,
        AVG(price) OVER (ORDER BY ts ROWS BETWEEN 47 PRECEDING AND 24 PRECEDING) AS roll_mean
    FROM grid_prices
    """
    assert _rule_ids(sql) == set()


def test_cl003_catches_global_scalar_subquery_without_time_filter() -> None:
    sql = """
    SELECT
        ts,
        price - (SELECT AVG(price) FROM grid_prices) AS centered_price
    FROM grid_prices
    """
    assert "CL003" in _rule_ids(sql)


def test_cl003_allows_correlated_point_in_time_subquery() -> None:
    sql = """
    SELECT
        t1.ts,
        (SELECT AVG(t2.price) FROM grid_prices t2 WHERE t2.ts < t1.ts) AS hist_avg
    FROM grid_prices t1
    """
    assert "CL003" not in _rule_ids(sql)


def test_cl004_catches_non_causal_entity_join_but_allows_asof_and_time_bound() -> None:
    leaky = """
    SELECT e.user_id, e.event_time, p.credit_score
    FROM loan_events e
    JOIN customer_profiles p ON e.user_id = p.user_id
    """
    assert "CL004" in _rule_ids(leaky)

    safe_pit = """
    SELECT e.user_id, e.event_time, p.credit_score
    FROM loan_events e
    JOIN customer_profiles p
      ON e.user_id = p.user_id AND p.updated_at <= e.event_time
    """
    assert "CL004" not in _rule_ids(safe_pit)

    safe_dim = """
    SELECT e.ts, h.is_german_holiday
    FROM grid_events e
    LEFT JOIN dim_german_holidays h ON e.day_id = h.day_id
    """
    assert "CL004" not in _rule_ids(safe_dim)


def test_cl005_catches_target_leakage_through_cte_lineage() -> None:
    sql = """
    WITH staged AS (
        SELECT ts, is_fraud AS fraud_indicator, amount
        FROM transactions
    )
    SELECT
        ts,
        amount,
        CASE WHEN fraud_indicator = 1 THEN amount * 2 ELSE amount END AS suspicious_score
    FROM staged
    """
    assert "CL005" in _rule_ids(sql)


def test_cl005_allows_lagged_target_and_direct_target_passthrough() -> None:
    cfg = ChronolintConfig(target_columns={"price_eur_mwh"})
    sql = """
    SELECT
        timestamp_utc,
        price_eur_mwh,
        LAG(price_eur_mwh, 24) OVER (ORDER BY timestamp_utc) AS price_lag_24h,
        AVG(price_eur_mwh) OVER (ORDER BY timestamp_utc ROWS BETWEEN 47 PRECEDING AND 24 PRECEDING) AS roll_mean
    FROM stg_grid
    """
    assert _rule_ids(sql, cfg) == set()


def test_cl006_catches_descending_time_order_reversing_causal_window() -> None:
    sql = """
    SELECT
        event_timestamp,
        LAG(price, 1) OVER (ORDER BY event_timestamp DESC) AS inverted_lag
    FROM orders
    """
    assert "CL006" in _rule_ids(sql)


def test_dbt_jinja_templates_parse_cleanly_and_preserve_inline_ignore() -> None:
    dbt_sql = """
    {{ config(materialized='table') }}
    SELECT
        event_time,
        LEAD(revenue, 1) OVER (ORDER BY event_time) AS leaked_rev,
        AVG(revenue) OVER (PARTITION BY region) AS ignored_avg -- chronolint: ignore[CL002]
    FROM {{ ref('stg_orders') }}
    """
    ids = _rule_ids(dbt_sql)
    assert "CL001" in ids
    assert "CL002" not in ids
