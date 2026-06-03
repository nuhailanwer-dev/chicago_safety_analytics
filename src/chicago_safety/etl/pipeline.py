"""End-to-end Step 3 driver: Extract -> Transform -> Load."""
from __future__ import annotations

import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.etl import extract_crimes, extract_geo, extract_stations
from chicago_safety.etl.load import (
    build_dim_arrest,
    build_dim_crime_type,
    build_dim_location,
    build_dim_station,
    build_dim_time,
    build_fact_crime,
    load_to_warehouse,
    quick_sanity_counts,
)
from chicago_safety.etl.transform import transform_crimes

log = get_logger(__name__)


def _load_community_name_map() -> dict[str, str]:
    """Read community_areas staging file and build {area_number: community_name}."""
    try:
        import geopandas as gpd
        path = settings.paths.staging / "community_areas.gpkg"
        if not path.exists():
            return {}
        gdf = gpd.read_file(path)
        # CoC GeoJSON column names vary; try a few standard ones
        num_col = next((c for c in ("area_numbe", "area_num_1", "community", "AREA_NUM_1") if c in gdf.columns), None)
        name_col = next((c for c in ("community", "name", "COMMUNITY") if c in gdf.columns), None)
        if num_col is None or name_col is None:
            return {}
        return {str(int(float(n))): str(name) for n, name in zip(gdf[num_col], gdf[name_col])}
    except Exception as exc:
        log.warning("Couldn't load community-name map: %s", exc)
        return {}


def run(if_exists: str = "replace") -> dict[str, int]:
    log.info("=== STEP 3 — ETL ===")

    # Extract
    crimes_pq = extract_crimes.extract()
    stations_pq = extract_stations.extract()
    try:
        extract_geo.extract()
    except Exception as exc:
        # Geo is optional — pyogrio raises DataSourceError not FileNotFoundError
        # when the input is missing, so we catch broadly.
        log.warning("Geo extract skipped (%s)", exc)

    # Transform
    crimes = pd.read_parquet(crimes_pq)
    stations = pd.read_parquet(stations_pq)
    crimes = transform_crimes(crimes, stations=stations)

    # Build dims + fact
    log.info("Building dimensions...")
    community_names = _load_community_name_map()
    dim_time = build_dim_time(crimes)
    dim_location = build_dim_location(crimes, community_names=community_names)
    dim_crime_type = build_dim_crime_type(crimes)
    dim_station = build_dim_station(stations)
    dim_arrest = build_dim_arrest()
    fact = build_fact_crime(crimes, dim_time, dim_location, dim_crime_type, dim_station)
    log.info("Built dims: time=%d loc=%d type=%d station=%d  fact=%d",
             len(dim_time), len(dim_location), len(dim_crime_type), len(dim_station), len(fact))

    # Load
    load_to_warehouse(
        dim_time, dim_location, dim_crime_type, dim_station, dim_arrest, fact,
        if_exists=if_exists,
    )
    counts = quick_sanity_counts()
    log.info("Warehouse row counts: %s", counts)
    return counts


if __name__ == "__main__":
    run()
