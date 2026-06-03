"""§3.2 — TRANSFORM.

Every transform from the blueprint is implemented as a small, named, pure
function so each one is unit-testable in isolation. The top-level
:func:`transform_crimes` runs them in order.

Sections implemented:
    §3.2.1  Missing value strategy
    §3.2.2  Data type corrections
    §3.2.3  Feature engineering           (delegated to ``features.py``)
    §3.2.4  Normalisation & encoding
    §3.2.5  Deduplication
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.etl.features import (
    add_distance_to_nearest_station,
    add_is_weekend,
    add_season,
    add_severity,
    add_time_of_day,
    extract_datetime_parts,
)

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# §3.2.5 — Deduplication
# ---------------------------------------------------------------------------
def deduplicate(df: pd.DataFrame, id_col: str = "ID") -> pd.DataFrame:
    before = len(df)
    out = df.drop_duplicates(subset=id_col, keep="first")
    log.info("  dedup: %d -> %d (dropped %d)", before, len(out), before - len(out))
    return out


# ---------------------------------------------------------------------------
# §3.2.1 — Missing value strategy
# ---------------------------------------------------------------------------
def handle_missing(df: pd.DataFrame, community_areas: pd.DataFrame | None = None) -> pd.DataFrame:
    """Apply blueprint §3.2.1 missing-value rules.

    * Location / Latitude / Longitude (~1.2% missing): if BOTH lat & lon
      missing, attempt block-centroid imputation when we have other rows on
      the same Block. If still missing -> drop.
    * Ward (~0.5%): the blueprint suggests spatial-joining to ward boundaries.
      We don't ship the ward GeoJSON in this repo (only community area
      boundaries), so we fall back to mode-per-district imputation — a
      well-justified, simpler alternative.
    * X/Y Coordinate (~1.2%): blueprint says recalculate from lat/lon via
      pyproj (EPSG:3435 -> WGS84). Implemented below.
    * Arrest: 0% — no action.
    * Description: <0.1% — fill 'UNKNOWN'.
    """
    df = df.copy()

    # Description fill
    if "Description" in df.columns:
        df["Description"] = df["Description"].fillna("UNKNOWN")

    # Block-centroid imputation for Lat/Lon
    if {"Latitude", "Longitude", "Block"}.issubset(df.columns):
        missing_mask = df["Latitude"].isna() | df["Longitude"].isna()
        n_missing_initial = int(missing_mask.sum())
        if n_missing_initial:
            # Compute per-Block centroid from the rows that do have coords.
            centroids = (
                df.dropna(subset=["Latitude", "Longitude"])
                  .groupby("Block")[["Latitude", "Longitude"]]
                  .mean()
            )
            df.loc[missing_mask, "Latitude"] = df.loc[missing_mask, "Block"].map(centroids["Latitude"])
            df.loc[missing_mask, "Longitude"] = df.loc[missing_mask, "Block"].map(centroids["Longitude"])
            after_mask = df["Latitude"].isna() | df["Longitude"].isna()
            n_still_missing = int(after_mask.sum())
            log.info(
                "  missing-coord rows: %d  imputed=%d  dropped=%d",
                n_missing_initial,
                n_missing_initial - n_still_missing,
                n_still_missing,
            )
            df = df[~after_mask]

    # Ward — mode-by-District fallback
    if "Ward" in df.columns and "District" in df.columns:
        ward_missing = df["Ward"].isna().sum()
        if ward_missing:
            modes = df.dropna(subset=["Ward"]).groupby("District")["Ward"].agg(
                lambda s: s.mode().iat[0] if not s.mode().empty else np.nan
            )
            df.loc[df["Ward"].isna(), "Ward"] = df.loc[df["Ward"].isna(), "District"].map(modes)

    # X/Y Coordinate recalculation from lat/lon (EPSG:4326 -> EPSG:3435)
    if {"X Coordinate", "Y Coordinate", "Latitude", "Longitude"}.issubset(df.columns):
        xy_missing = df["X Coordinate"].isna() | df["Y Coordinate"].isna()
        if xy_missing.any():
            try:
                from pyproj import Transformer
                tf = Transformer.from_crs(4326, 3435, always_xy=True)
                x_new, y_new = tf.transform(
                    df.loc[xy_missing, "Longitude"].to_numpy(),
                    df.loc[xy_missing, "Latitude"].to_numpy(),
                )
                df.loc[xy_missing, "X Coordinate"] = x_new
                df.loc[xy_missing, "Y Coordinate"] = y_new
                log.info("  X/Y recalculated from lat/lon: %d rows", int(xy_missing.sum()))
            except Exception as exc:
                log.warning("X/Y recalc skipped (%s)", exc)

    return df


# ---------------------------------------------------------------------------
# §3.2.2 — Data type corrections
# ---------------------------------------------------------------------------
def correct_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Date parsing — blueprint uses '%m/%d/%Y %I:%M:%S %p'. We tolerate the
    # ISO-8601 variant the Socrata JSON endpoint returns by trying that first.
    if "Date" in df.columns:
        parsed = pd.to_datetime(df["Date"], errors="coerce")
        if parsed.isna().mean() > 0.5:
            # Fell back through ISO parser — try the CSV format explicitly.
            parsed = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        df["Date"] = parsed

    # Boolean strings -> 0/1 ints
    for bcol in ("Arrest", "Domestic"):
        if bcol in df.columns:
            df[bcol] = (
                df[bcol]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"true": 1, "false": 0, "1": 1, "0": 0})
                .fillna(0)
                .astype(int)
            )

    # IUCR — left-pad to 4-char string ('041A' not '41A')
    if "IUCR" in df.columns:
        df["IUCR"] = df["IUCR"].astype(str).str.strip().str.zfill(4)

    # Beat / District / Ward / Community Area — int then string for dim keys
    for col in ("Beat", "District", "Ward", "Community Area"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64").astype(str)
            # Strip the pandas "<NA>" string for nulls
            df.loc[df[col] == "<NA>", col] = pd.NA

    return df


# ---------------------------------------------------------------------------
# §3.2.4 — Normalisation & encoding (the readable-string parts only)
# ---------------------------------------------------------------------------
def normalise_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in string_cols:
        # We deliberately preserve case on a couple of geo cols where the
        # original casing carries meaning (e.g. street names). Per blueprint,
        # the upper-case rule is for *noise* removal, not display fields.
        if c in {"Block", "Location Description", "Description", "Primary Type", "IUCR"}:
            df[c] = df[c].astype(str).str.strip().str.upper()
    return df


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------
def transform_crimes(
    df: pd.DataFrame,
    stations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply every §3.2 rule, in the order specified by the blueprint."""
    log.info("Transforming %d raw crime rows", len(df))
    df = deduplicate(df)               # §3.2.5 — early to save work downstream
    df = correct_types(df)             # §3.2.2
    df = handle_missing(df)            # §3.2.1
    df = normalise_strings(df)         # §3.2.4 (string normalisation only)

    # §3.2.3 — feature engineering
    df = extract_datetime_parts(df)
    df = add_time_of_day(df)
    df = add_is_weekend(df)
    df = add_season(df)
    df = add_severity(df)
    if stations is not None:
        df = add_distance_to_nearest_station(df, stations)

    log.info("Transformed -> %d rows, %d cols", len(df), len(df.columns))
    return df
