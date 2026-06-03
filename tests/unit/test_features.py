"""Unit tests for feature engineering primitives (§3.2.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chicago_safety.etl.features import (
    _haversine_km,
    add_distance_to_nearest_station,
    add_is_weekend,
    add_season,
    add_severity,
    add_time_of_day,
    extract_datetime_parts,
)


def _crimes_skel() -> pd.DataFrame:
    return pd.DataFrame({
        "Date": pd.to_datetime([
            "2022-01-15 03:00:00",   # Sat night
            "2022-04-15 10:00:00",   # Fri morning
            "2022-07-04 14:30:00",   # Mon afternoon
            "2022-12-25 21:00:00",   # Sun evening
        ]),
        "Primary Type": ["THEFT", "BATTERY", "HOMICIDE", "NARCOTICS"],
        "Latitude":  [41.88, 41.90, 41.85, 41.95],
        "Longitude": [-87.62, -87.65, -87.70, -87.60],
    })


def test_extract_datetime_parts_pulls_all_components():
    df = extract_datetime_parts(_crimes_skel())
    assert {"Year", "Month", "Day", "Hour", "DayOfWeek", "Quarter", "WeekOfYear"}.issubset(df.columns)
    assert df.loc[0, "Hour"] == 3
    assert df.loc[0, "Year"] == 2022
    assert df.loc[2, "Month"] == 7
    assert df.loc[3, "DayOfWeek"] == "Sunday"
    assert df.loc[2, "Quarter"] == 3


def test_time_of_day_buckets():
    df = add_time_of_day(extract_datetime_parts(_crimes_skel()))
    assert df.loc[0, "time_of_day"] == "Night"       # 3am
    assert df.loc[1, "time_of_day"] == "Morning"     # 10am
    assert df.loc[2, "time_of_day"] == "Afternoon"   # 2:30pm
    assert df.loc[3, "time_of_day"] == "Evening"     # 9pm


def test_is_weekend_only_sat_sun():
    df = add_is_weekend(extract_datetime_parts(_crimes_skel()))
    # 2022-01-15 is Saturday, 2022-12-25 is Sunday
    assert df.loc[0, "is_weekend"] == 1
    assert df.loc[3, "is_weekend"] == 1
    # 2022-04-15 was Friday
    assert df.loc[1, "is_weekend"] == 0


def test_season_mapping():
    df = add_season(extract_datetime_parts(_crimes_skel()))
    assert df.loc[0, "season"] == "Winter"   # Jan
    assert df.loc[1, "season"] == "Spring"   # Apr
    assert df.loc[2, "season"] == "Summer"   # Jul
    assert df.loc[3, "season"] == "Winter"   # Dec


def test_severity_lookup_assigns_known_types():
    df = add_severity(_crimes_skel())
    assert df.loc[2, "crime_severity"] == 5   # HOMICIDE -> 5
    assert df.loc[1, "crime_severity"] == 4   # BATTERY -> 4
    assert df.loc[0, "crime_severity"] == 2   # THEFT -> 2
    assert df.loc[3, "crime_severity"] == 3   # NARCOTICS -> 3


def test_severity_unknown_falls_back_to_2():
    df = pd.DataFrame({"Primary Type": ["BLEH UNKNOWN"]})
    out = add_severity(df)
    assert out.loc[0, "crime_severity"] == 2


def test_haversine_zero_distance_is_zero():
    d = _haversine_km(np.array([41.88]), np.array([-87.62]),
                      np.array([41.88]), np.array([-87.62]))
    assert pytest.approx(d[0], abs=1e-6) == 0.0


def test_haversine_one_degree_lat_is_about_111_km():
    d = _haversine_km(np.array([0.0]), np.array([0.0]),
                      np.array([1.0]), np.array([0.0]))
    assert 110.0 < d[0] < 112.0


def test_distance_to_nearest_station_picks_closest():
    crimes = pd.DataFrame({"Latitude": [41.88], "Longitude": [-87.62]})
    stations = pd.DataFrame({
        "District": ["1", "2"],
        "Latitude":  [41.88, 42.0],     # station 1 is the same point
        "Longitude": [-87.62, -87.5],
    })
    out = add_distance_to_nearest_station(crimes, stations)
    assert out.loc[0, "nearest_station_district"] == "1"
    assert out.loc[0, "distance_to_station_km"] < 0.01


def test_add_is_weekend_requires_dayofweek():
    with pytest.raises(ValueError, match="DayOfWeek"):
        add_is_weekend(pd.DataFrame({"foo": [1]}))
