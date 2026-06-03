"""§3.2.3 — Feature engineering primitives.

Each function takes a DataFrame and returns a new one with added columns,
so they compose. They are pure (no I/O) which makes them trivial to test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import severity_lookup

log = get_logger(__name__)


# Hour bucket lookup (blueprint §3.2.3)
def _bucket_hour(h: int) -> str:
    if 0 <= h <= 5:
        return "Night"
    if 6 <= h <= 11:
        return "Morning"
    if 12 <= h <= 17:
        return "Afternoon"
    return "Evening"


def extract_datetime_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Pull Year / Month / Day / Hour / DayOfWeek / Quarter from `Date`.

    Idempotent: if these columns already exist (from the source CSV), we
    leave them alone EXCEPT for fields that are reliably derivable.
    """
    if "Date" not in df.columns or not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        log.warning("extract_datetime_parts called but Date is not datetime — skipping")
        return df

    df = df.copy()
    dt = df["Date"]
    df["Hour"] = dt.dt.hour.astype("int16")
    # Year/Month/Day may already exist as ints — overwrite to guarantee dtype.
    df["Year"] = dt.dt.year.astype("int16")
    df["Month"] = dt.dt.month.astype("int8")
    df["Day"] = dt.dt.day.astype("int8")
    df["DayOfWeek"] = dt.dt.day_name()
    df["Quarter"] = dt.dt.quarter.astype("int8")
    df["WeekOfYear"] = dt.dt.isocalendar().week.astype("int8")
    return df


def add_time_of_day(df: pd.DataFrame) -> pd.DataFrame:
    """Categorise Hour into Night / Morning / Afternoon / Evening."""
    if "Hour" not in df.columns:
        raise ValueError("add_time_of_day requires `Hour` column — run extract_datetime_parts first")
    df = df.copy()
    df["time_of_day"] = df["Hour"].map(_bucket_hour).astype("category")
    return df


def add_is_weekend(df: pd.DataFrame) -> pd.DataFrame:
    if "DayOfWeek" not in df.columns:
        raise ValueError("add_is_weekend requires `DayOfWeek` column")
    df = df.copy()
    df["is_weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype("int8")
    return df


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    if "Month" not in df.columns:
        raise ValueError("add_season requires `Month` column")
    df = df.copy()
    # Northern-hemisphere meteorological seasons
    bins = {1: "Winter", 2: "Winter", 12: "Winter",
            3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Fall",   10: "Fall",  11: "Fall"}
    df["season"] = df["Month"].map(bins).astype("category")
    return df


def add_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordinal `crime_severity` 1..5 from the lookup YAML.

    Unknown types fall back to 2 (a neutral 'property-class' default), which
    matches the implicit prior in the lookup table.
    """
    if "Primary Type" not in df.columns:
        raise ValueError("add_severity requires `Primary Type` column")
    df = df.copy()
    lookup = severity_lookup()
    df["crime_severity"] = (
        df["Primary Type"].astype(str).str.upper().map(lookup).fillna(2).astype("int8")
    )
    return df


# ---------------------------------------------------------------------------
# distance_to_nearest_station — haversine, vectorised
# ---------------------------------------------------------------------------
_R_EARTH_KM = 6371.0088


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1r = np.radians(lat1)
    lat2r = np.radians(lat2)
    dlat = lat2r - lat1r
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * _R_EARTH_KM * np.arcsin(np.sqrt(a))


def add_distance_to_nearest_station(
    df: pd.DataFrame,
    stations: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
) -> pd.DataFrame:
    """Add ``distance_to_station_km`` and ``nearest_station_district``.

    Vectorised: O(N * S) where S=25 stations — cheap even at 2M rows.
    """
    if {lat_col, lon_col}.difference(df.columns):
        raise ValueError(f"need {lat_col} and {lon_col} columns")
    if {"Latitude", "Longitude", "District"}.difference(stations.columns):
        raise ValueError("stations DF must have Latitude/Longitude/District columns")

    df = df.copy()
    s_lat = stations["Latitude"].astype(float).to_numpy()
    s_lon = stations["Longitude"].astype(float).to_numpy()
    s_dist = stations["District"].astype(str).to_numpy()

    crime_lat = df[lat_col].astype(float).to_numpy()
    crime_lon = df[lon_col].astype(float).to_numpy()

    # Distance matrix (rows = crimes, cols = stations)
    # Use broadcasting: shape (N,1) vs (1,S)
    dmat = _haversine_km(
        crime_lat[:, None], crime_lon[:, None], s_lat[None, :], s_lon[None, :]
    )
    nearest_idx = np.argmin(dmat, axis=1)
    nearest_dist = dmat[np.arange(len(df)), nearest_idx]

    df["distance_to_station_km"] = np.round(nearest_dist, 3)
    df["nearest_station_district"] = s_dist[nearest_idx]
    return df
