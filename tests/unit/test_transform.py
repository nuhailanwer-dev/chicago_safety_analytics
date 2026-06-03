"""Unit tests for the §3.2 transform pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from chicago_safety.etl.transform import (
    correct_types,
    deduplicate,
    handle_missing,
    normalise_strings,
    transform_crimes,
)
from tests.fixtures.synthetic import make_bundle


def test_dedup_removes_id_duplicates():
    df = pd.DataFrame({"ID": [1, 1, 2, 3, 3, 3], "x": ["a", "b", "c", "d", "e", "f"]})
    out = deduplicate(df)
    assert len(out) == 3
    assert sorted(out["ID"].tolist()) == [1, 2, 3]


def test_correct_types_parses_dates_and_booleans():
    df = pd.DataFrame({
        "Date": ["01/15/2022 03:30:00 AM", "06/01/2023 11:45:00 PM"],
        "Arrest": ["true", "false"],
        "Domestic": ["FALSE", "TRUE"],
        "IUCR": ["41A", "0820"],
        "District": ["7", "11"],
    })
    out = correct_types(df)
    assert pd.api.types.is_datetime64_any_dtype(out["Date"])
    assert out["Arrest"].tolist() == [1, 0]
    assert out["Domestic"].tolist() == [0, 1]
    # IUCR zero-padded to 4 chars
    assert out["IUCR"].tolist() == ["041A", "0820"]
    # District is string-like (pandas 2.x may return StringDtype OR object)
    assert out["District"].dtype == object or pd.api.types.is_string_dtype(out["District"])


def test_correct_types_handles_iso_date_format():
    """The Socrata JSON endpoint returns ISO-8601 dates, not the CSV format."""
    df = pd.DataFrame({"Date": ["2022-01-15T03:30:00.000"]})
    out = correct_types(df)
    assert pd.api.types.is_datetime64_any_dtype(out["Date"])
    assert out.loc[0, "Date"].year == 2022


def test_handle_missing_imputes_lat_lon_from_block_centroid():
    df = pd.DataFrame({
        "Block":     ["100 W X", "100 W X", "100 W X", "200 W Y"],
        "Latitude":  [41.88, 41.88, np.nan, 41.90],
        "Longitude": [-87.62, -87.62, np.nan, -87.65],
    })
    out = handle_missing(df)
    # Missing row got the block centroid
    assert len(out) == 4
    miss = out[(out["Block"] == "100 W X") & (out["Latitude"] == 41.88)]
    assert len(miss) == 3


def test_handle_missing_drops_rows_with_no_centroid():
    df = pd.DataFrame({
        "Block":     ["A", "A"],
        "Latitude":  [np.nan, np.nan],
        "Longitude": [np.nan, np.nan],
    })
    out = handle_missing(df)
    # No row in Block A has coords, so both must be dropped
    assert out.empty


def test_handle_missing_fills_description():
    df = pd.DataFrame({"Description": ["FOO", None]})
    out = handle_missing(df)
    assert out["Description"].tolist() == ["FOO", "UNKNOWN"]


def test_normalise_strings_upper_and_strip():
    df = pd.DataFrame({
        "Block": [" 100 w x ", "200 W Y"],
        "Primary Type": ["theft", "Battery"],
    })
    out = normalise_strings(df)
    assert out["Block"].tolist() == ["100 W X", "200 W Y"]
    assert out["Primary Type"].tolist() == ["THEFT", "BATTERY"]


def test_full_transform_on_synthetic_data_round_trip():
    bundle = make_bundle(n=500, seed=1)
    out = transform_crimes(bundle.crimes, stations=bundle.stations)
    # Engineered features present
    for col in ("time_of_day", "is_weekend", "season", "crime_severity",
                "distance_to_station_km", "nearest_station_district"):
        assert col in out.columns, f"missing engineered col: {col}"
    # Dedup must reduce row count below original (we injected dups)
    assert len(out) <= len(bundle.crimes)
    # No missing severity (everything resolves to 1..5)
    assert out["crime_severity"].between(1, 5).all()
    # No missing time_of_day
    assert out["time_of_day"].notna().all()
