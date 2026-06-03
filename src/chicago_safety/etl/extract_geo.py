"""§3.1.3 — Extract Community Areas GeoJSON into a GeoPackage staging file.

GeoPackage (.gpkg) is the preferred OGC spatial format: single file, indexed,
loads quickly with geopandas.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


def extract(raw_path: Path | None = None, out_path: Path | None = None) -> Path:
    raw = raw_path or (settings.paths.raw / "community_areas.geojson")
    out = out_path or (settings.paths.staging / "community_areas.gpkg")
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info("Extracting boundaries from %s", raw)
    gdf = gpd.read_file(raw)

    # Some CoC geo exports come without an explicit CRS — assume WGS84 (EPSG:4326).
    if gdf.crs is None:
        log.warning("Source GeoJSON had no CRS; assuming EPSG:4326 (WGS84)")
        gdf = gdf.set_crs(4326)

    # GeoPackage rejects overwriting a non-empty layer in some driver versions;
    # delete first for idempotence.
    if out.exists():
        out.unlink()
    gdf.to_file(out, driver="GPKG")
    log.info("  %d community-area polygons -> %s", len(gdf), out)
    return out


if __name__ == "__main__":
    extract()
