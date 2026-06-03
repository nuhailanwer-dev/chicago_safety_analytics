"""§3.3 — LOAD.

Takes the transformed crimes DataFrame + stations DataFrame and:
    1. Builds the five dimension tables (one row per unique combination).
    2. Looks up surrogate keys to populate the fact table.
    3. Writes everything to the warehouse in the order dictated by §3.3.2
       (dimensions first, then fact, then indexes).

The blueprint specifies pandas + SQLAlchemy `to_sql`. We use that here, but
in chunked mode so 2M rows don't blow memory on the driver.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd
from sqlalchemy import Engine, text

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import is_violent_lookup, settings
from chicago_safety.db import execute_ddl, get_engine

log = get_logger(__name__)

CHUNK_SIZE = 10_000


# ----- Dimension builders ----------------------------------------------------

def build_dim_time(crimes: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct calendar date in the data.

    Surrogate key = ``time_key`` (1-based int).
    """
    dates = pd.to_datetime(crimes["Date"]).dt.normalize().unique()
    df = pd.DataFrame({"full_date": pd.to_datetime(sorted(dates))})
    df["year"] = df["full_date"].dt.year.astype("int16")
    df["quarter"] = df["full_date"].dt.quarter.astype("int8")
    df["month"] = df["full_date"].dt.month.astype("int8")
    df["month_name"] = df["full_date"].dt.month_name()
    df["week_of_year"] = df["full_date"].dt.isocalendar().week.astype("int16")
    df["day_of_month"] = df["full_date"].dt.day.astype("int8")
    df["day_of_week"] = df["full_date"].dt.dayofweek.astype("int8")   # 0=Mon
    df["day_name"] = df["full_date"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    df["season"] = df["month"].map({1: "Winter", 2: "Winter", 12: "Winter",
                                    3: "Spring", 4: "Spring", 5: "Spring",
                                    6: "Summer", 7: "Summer", 8: "Summer",
                                    9: "Fall",   10: "Fall",  11: "Fall"})
    df.insert(0, "time_key", range(1, len(df) + 1))
    return df


def build_dim_location(crimes: pd.DataFrame, community_names: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per unique (district, ward, community_area, block) combo.

    The natural-key tuple used to lookup ``location_key`` in the fact merge is
    (district, ward, community_area, block). To guarantee that fact merge is
    m:1 we MUST dedupe on exactly that key here — picking the most common
    descriptor / station for ambiguous combos.
    """
    cols = ["District", "Ward", "Community Area", "Block",
            "Location Description", "Latitude", "Longitude", "nearest_station_district"]
    present = [c for c in cols if c in crimes.columns]
    df = crimes[present].copy()
    rename = {
        "Block": "block",
        "District": "district",
        "Ward": "ward",
        "Community Area": "community_area",
        "Location Description": "location_desc",
        "Latitude": "latitude",
        "Longitude": "longitude",
    }
    df = df.rename(columns=rename)

    key_cols = [c for c in ("district", "ward", "community_area", "block") if c in df.columns]

    # Aggregate to one row per natural-key tuple:
    #   * latitude / longitude  -> mean (block centroid)
    #   * location_desc         -> mode (most common)
    #   * nearest_station_district -> mode
    agg_map: dict[str, object] = {}
    for c in df.columns:
        if c in key_cols:
            continue
        if c in ("latitude", "longitude"):
            agg_map[c] = "mean"
        else:
            # mode-of-first (deterministic given stable input ordering)
            agg_map[c] = lambda s: s.mode().iat[0] if not s.mode().empty else None

    if key_cols:
        df = df.groupby(key_cols, dropna=False, as_index=False).agg(agg_map)
    else:
        df = df.drop_duplicates().reset_index(drop=True)

    if community_names is not None and "community_area" in df.columns:
        df["community_name"] = df["community_area"].map(community_names)
    else:
        df["community_name"] = None
    df.insert(0, "location_key", range(1, len(df) + 1))
    return df


def build_dim_crime_type(crimes: pd.DataFrame) -> pd.DataFrame:
    """One row per unique (iucr, primary_type, description) combo.

    Like ``build_dim_location``, the natural key here must match the fact
    builder's merge keys — otherwise the fact join expands rows.
    """
    cols = ["IUCR", "Primary Type", "Description", "FBI Code", "crime_severity"]
    present = [c for c in cols if c in crimes.columns]
    df = crimes[present].copy()
    rename = {"IUCR": "iucr", "Primary Type": "primary_type",
              "Description": "description", "FBI Code": "fbi_code",
              "crime_severity": "severity_score"}
    df = df.rename(columns=rename)

    key_cols = ["iucr", "primary_type", "description"]
    # Keep the first (deterministic) FBI / severity per natural-key tuple.
    df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)

    if "fbi_code" not in df.columns:
        df["fbi_code"] = None

    violent = is_violent_lookup()
    df["is_violent"] = df["primary_type"].astype(str).str.upper().isin(violent)
    df.insert(0, "crime_type_key", range(1, len(df) + 1))
    return df


def build_dim_station(stations: pd.DataFrame) -> pd.DataFrame:
    df = stations.copy()
    rename = {
        "District": "district",
        "District Name": "station_name",
        "Address": "address",
        "City": "city",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "Phone": "phone",
    }
    df = df.rename(columns=rename)
    keep = [c for c in ("district", "station_name", "address", "city",
                        "latitude", "longitude", "phone") if c in df.columns]
    df = df[keep].copy()
    if "city" not in df.columns:
        df["city"] = "Chicago"
    # District is a varchar in dim_station; ensure consistent type.
    df["district"] = df["district"].astype(str)
    df.insert(0, "station_key", range(1, len(df) + 1))
    return df


def build_dim_arrest() -> pd.DataFrame:
    """Degenerate dimension — two rows."""
    return pd.DataFrame(
        [{"arrest_key": 1, "arrest_flag": True,  "arrest_label": "Arrest"},
         {"arrest_key": 2, "arrest_flag": False, "arrest_label": "No Arrest"}]
    )


# ----- Fact builder ----------------------------------------------------------

def build_fact_crime(
    crimes: pd.DataFrame,
    dim_time: pd.DataFrame,
    dim_location: pd.DataFrame,
    dim_crime_type: pd.DataFrame,
    dim_station: pd.DataFrame,
) -> pd.DataFrame:
    """Join surrogate keys back onto the source rows.

    Every merge is m:1 (validated by SQLAlchemy-style assert) — if any dim
    builder regresses and accidentally allows dup natural keys, this fact
    builder crashes loudly instead of silently inflating row counts.
    """
    f = crimes.copy().reset_index(drop=True)
    f["full_date"] = pd.to_datetime(f["Date"]).dt.normalize()
    f = f.merge(dim_time[["time_key", "full_date"]], on="full_date",
                how="left", validate="m:1")

    loc_keys = ["District", "Ward", "Community Area", "Block"]
    loc_present = [c for c in loc_keys if c in f.columns]
    loc_rename = {"District": "district", "Ward": "ward",
                  "Community Area": "community_area", "Block": "block"}
    f_for_loc = f[loc_present].rename(columns=loc_rename)
    dim_loc_match_cols = [loc_rename[c] for c in loc_present]
    f["location_key"] = (
        f_for_loc.merge(
            dim_location[["location_key"] + dim_loc_match_cols],
            on=dim_loc_match_cols, how="left", validate="m:1"
        )["location_key"].to_numpy()
    )

    type_keys = ["IUCR", "Primary Type", "Description"]
    type_rename = {"IUCR": "iucr", "Primary Type": "primary_type", "Description": "description"}
    f_for_type = f[type_keys].rename(columns=type_rename)
    f["crime_type_key"] = (
        f_for_type.merge(
            dim_crime_type[["crime_type_key", "iucr", "primary_type", "description"]],
            on=["iucr", "primary_type", "description"], how="left", validate="m:1"
        )["crime_type_key"].to_numpy()
    )

    f["station_key"] = (
        pd.DataFrame({"district": f["nearest_station_district"].astype(str)})
        .merge(dim_station[["station_key", "district"]],
               on="district", how="left", validate="m:1")
        ["station_key"].to_numpy()
    )

    fact = pd.DataFrame({
        "crime_id": pd.to_numeric(f["ID"], errors="coerce").astype("Int64"),
        "time_key": f["time_key"].astype("Int64"),
        "location_key": f["location_key"].astype("Int64"),
        "crime_type_key": f["crime_type_key"].astype("Int64"),
        "station_key": f["station_key"].astype("Int64"),
        "hour_of_day": f["Hour"].astype("int16"),
        "time_of_day": f["time_of_day"].astype(str),
        "arrest_made": f["Arrest"].astype(bool),
        "domestic": f["Domestic"].astype(bool),
        "distance_to_station": f.get("distance_to_station_km"),
        "crime_count": 1,
    })

    before = len(fact)
    fact = fact.dropna(subset=["time_key", "location_key", "crime_type_key", "station_key", "crime_id"])
    if before != len(fact):
        log.warning("  dropped %d fact rows with NULL FK after key lookup", before - len(fact))
    return fact


# ----- Write to warehouse ----------------------------------------------------

def _to_sql(df: pd.DataFrame, name: str, engine: Engine, if_exists: str = "replace") -> None:
    log.info("  writing %s (%d rows, mode=%s)", name, len(df), if_exists)
    df.to_sql(name, engine, if_exists=if_exists, index=False, chunksize=CHUNK_SIZE, method="multi")


def load_to_warehouse(
    dim_time: pd.DataFrame,
    dim_location: pd.DataFrame,
    dim_crime_type: pd.DataFrame,
    dim_station: pd.DataFrame,
    dim_arrest: pd.DataFrame,
    fact_crime: pd.DataFrame,
    if_exists: str = "replace",
    engine: Engine | None = None,
) -> None:
    """Blueprint §3.3.2 sequence — dims first, then fact, then indexes."""
    eng = engine or get_engine()

    # Build the schema (DDL files) first when replacing — guarantees correct
    # column types & FK constraints. For 'append' mode, assume schema exists.
    if if_exists == "replace":
        from chicago_safety.warehouse.schema import create_schema
        create_schema(eng)

    # When using create_schema we let DDL define the table — so use 'append'
    # when writing rows; otherwise pandas would drop & recreate, losing FKs.
    write_mode = "append" if if_exists == "replace" else if_exists

    _to_sql(dim_time, "dim_time", eng, if_exists=write_mode)
    _to_sql(dim_location, "dim_location", eng, if_exists=write_mode)
    _to_sql(dim_crime_type, "dim_crime_type", eng, if_exists=write_mode)
    _to_sql(dim_station, "dim_station", eng, if_exists=write_mode)
    _to_sql(dim_arrest, "dim_arrest", eng, if_exists=write_mode)
    _to_sql(fact_crime, "fact_crime", eng, if_exists=write_mode)

    # Indexes — built after bulk load (blueprint §3.3.2)
    from chicago_safety.warehouse.schema import create_indexes
    create_indexes(eng)


def quick_sanity_counts(engine: Engine | None = None) -> dict[str, int]:
    """Return row counts per table — useful for smoke tests + the CLI summary."""
    eng = engine or get_engine()
    tables = ("dim_time", "dim_location", "dim_crime_type",
              "dim_station", "dim_arrest", "fact_crime")
    out: dict[str, int] = {}
    with eng.connect() as conn:
        for t in tables:
            out[t] = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one()
    return out
