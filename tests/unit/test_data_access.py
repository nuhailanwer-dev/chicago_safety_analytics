"""Unit tests for the mining data-access SQL layer.

Runs the canned SQL strings against the loaded fixture warehouse and verifies
the shape / non-emptiness of the result frames — guards against accidental
schema drift breaking the mining modules.
"""
from __future__ import annotations

from chicago_safety.mining.data_access import (
    ARREST_PROPORTION_SQL,
    DISTRICT_SCATTER_SQL,
    HOUR_DAY_HEATMAP_SQL,
    MONTHLY_TREND_SQL,
    TOP_CRIME_TYPES_SQL,
    load_association_frame,
    load_classification_frame,
    load_clustering_frame,
    load_regression_frame,
    run_sql,
)


def test_classification_frame_has_target_and_features(loaded_engine):
    df = load_classification_frame(loaded_engine)
    assert "arrest_made" in df.columns
    for c in ("severity_score", "hour_of_day", "is_weekend",
              "season", "district", "distance_to_station"):
        assert c in df.columns
    assert len(df) > 0


def test_clustering_frame_aggregates_per_community_area(loaded_engine):
    df = load_clustering_frame(loaded_engine)
    assert "community_area" in df.columns
    for c in ("total_crimes", "pct_violent", "pct_domestic",
              "pct_night_crimes", "avg_distance_to_station", "arrest_rate"):
        assert c in df.columns
    # community_area should be unique in the result
    assert df["community_area"].is_unique


def test_association_frame_has_district_week_grain(loaded_engine):
    df = load_association_frame(loaded_engine)
    for c in ("district", "year", "week_of_year", "primary_type"):
        assert c in df.columns
    assert len(df) > 0


def test_regression_frame_has_monthly_grain(loaded_engine):
    df = load_regression_frame(loaded_engine)
    for c in ("district", "year", "month", "quarter", "crime_count"):
        assert c in df.columns
    # Should have at most 12 rows per (district, year)
    grp = df.groupby(["district", "year"]).size()
    assert (grp <= 12).all()


def test_monthly_trend_orders_by_year_month(loaded_engine):
    df = run_sql(MONTHLY_TREND_SQL, loaded_engine)
    assert df.equals(df.sort_values(["year", "month"]).reset_index(drop=True))


def test_top_crime_types_limit_15(loaded_engine):
    df = run_sql(TOP_CRIME_TYPES_SQL, loaded_engine)
    assert len(df) <= 15
    # Descending by count
    assert (df["cnt"].values[:-1] >= df["cnt"].values[1:]).all()


def test_hour_day_heatmap_covers_24_hours(loaded_engine):
    df = run_sql(HOUR_DAY_HEATMAP_SQL, loaded_engine)
    assert df["hour_of_day"].between(0, 23).all()


def test_district_scatter_returns_arrest_rate_in_pct(loaded_engine):
    df = run_sql(DISTRICT_SCATTER_SQL, loaded_engine).dropna()
    assert df["arrest_rate"].between(0, 100).all()


def test_arrest_proportion_two_groups_or_fewer(loaded_engine):
    df = run_sql(ARREST_PROPORTION_SQL, loaded_engine)
    assert len(df) <= 2
