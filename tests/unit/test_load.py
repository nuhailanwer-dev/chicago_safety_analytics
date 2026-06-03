"""Unit tests for the §3.3 dim/fact builders."""
from __future__ import annotations

import pandas as pd

from chicago_safety.etl.load import (
    build_dim_arrest,
    build_dim_crime_type,
    build_dim_location,
    build_dim_station,
    build_dim_time,
    build_fact_crime,
)


def test_dim_arrest_has_two_rows():
    df = build_dim_arrest()
    assert len(df) == 2
    assert set(df["arrest_label"]) == {"Arrest", "No Arrest"}


def test_dim_time_one_row_per_date(transformed_crimes):
    df = build_dim_time(transformed_crimes)
    # primary key is unique
    assert df["time_key"].is_unique
    assert df["full_date"].is_unique
    # All required cols present
    required = {"time_key", "full_date", "year", "quarter", "month",
                "month_name", "week_of_year", "day_of_month",
                "day_of_week", "day_name", "is_weekend", "season"}
    assert required.issubset(set(df.columns))


def test_dim_time_day_of_week_is_zero_indexed_monday(transformed_crimes):
    df = build_dim_time(transformed_crimes)
    # 0=Mon..6=Sun per blueprint
    assert df["day_of_week"].between(0, 6).all()


def test_dim_location_unique_per_combo(transformed_crimes):
    df = build_dim_location(transformed_crimes)
    assert df["location_key"].is_unique
    # No row should have all-null FK lookup fields
    keys = ["district", "ward", "community_area", "block"]
    present = [k for k in keys if k in df.columns]
    assert df[present].notna().any(axis=1).all()


def test_dim_crime_type_severity_in_range(transformed_crimes):
    df = build_dim_crime_type(transformed_crimes)
    assert df["crime_type_key"].is_unique
    assert df["severity_score"].between(1, 5).all()
    assert df["is_violent"].dtype == bool


def test_dim_station_uses_district_as_business_key(synthetic_bundle):
    df = build_dim_station(synthetic_bundle.stations)
    assert df["station_key"].is_unique
    assert df["district"].is_unique     # each district has one station


def test_fact_rows_reference_all_dim_keys(transformed_crimes, synthetic_bundle):
    dim_time = build_dim_time(transformed_crimes)
    dim_loc  = build_dim_location(transformed_crimes)
    dim_type = build_dim_crime_type(transformed_crimes)
    dim_stn  = build_dim_station(synthetic_bundle.stations)
    fact = build_fact_crime(transformed_crimes, dim_time, dim_loc, dim_type, dim_stn)

    assert len(fact) > 0
    # No null FKs after the drop step in build_fact_crime
    for k in ("time_key", "location_key", "crime_type_key", "station_key", "crime_id"):
        assert fact[k].notna().all(), f"{k} has NULLs"
    # FK values must be among the dim PKs
    assert fact["time_key"].isin(dim_time["time_key"]).all()
    assert fact["location_key"].isin(dim_loc["location_key"]).all()
    assert fact["crime_type_key"].isin(dim_type["crime_type_key"]).all()
    assert fact["station_key"].isin(dim_stn["station_key"]).all()


def test_fact_crime_count_is_one(transformed_crimes, synthetic_bundle):
    dim_time = build_dim_time(transformed_crimes)
    dim_loc  = build_dim_location(transformed_crimes)
    dim_type = build_dim_crime_type(transformed_crimes)
    dim_stn  = build_dim_station(synthetic_bundle.stations)
    fact = build_fact_crime(transformed_crimes, dim_time, dim_loc, dim_type, dim_stn)
    assert (fact["crime_count"] == 1).all()
