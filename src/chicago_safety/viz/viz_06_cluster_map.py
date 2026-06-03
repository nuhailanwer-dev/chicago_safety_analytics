"""VIZ-06 — Spatial Cluster Map of Chicago.

* community-area polygons drawn from the GeoPackage staged in §3.1.3
* points coloured by K-Means cluster (§5.3 output)
* police stations overlaid as black star markers
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.data_access import run_sql
from chicago_safety.viz.base import CLUSTER_PALETTE, save_figure, setup_style

log = get_logger(__name__)

LOCATIONS_SQL = """
SELECT l.community_area, l.latitude, l.longitude
FROM dim_location l
WHERE l.latitude IS NOT NULL AND l.longitude IS NOT NULL
"""

STATIONS_SQL = "SELECT district, latitude, longitude FROM dim_station"


def _load_clusters() -> dict[str, int]:
    metrics = settings.paths.models / "clustering_metrics.json"
    if not metrics.exists():
        return {}
    data = json.loads(metrics.read_text())
    return {str(k): int(v) for k, v in data.get("assignments", {}).items()}


def render() -> Path:
    setup_style()
    locs = run_sql(LOCATIONS_SQL).dropna()
    stations = run_sql(STATIONS_SQL).dropna()
    clusters = _load_clusters()

    if locs.empty:
        log.warning("VIZ-06: no locations available; rendering empty placeholder")

    locs["community_area"] = locs["community_area"].astype(str)
    locs["cluster"] = locs["community_area"].map(clusters).fillna(-1).astype(int)

    fig, ax = plt.subplots(figsize=(11, 12))

    # Try to overlay community-area polygons (best effort — skip if missing)
    try:
        import geopandas as gpd
        gpkg = settings.paths.staging / "community_areas.gpkg"
        if gpkg.exists():
            gdf = gpd.read_file(gpkg)
            gdf.plot(ax=ax, edgecolor="lightgrey", facecolor="white", linewidth=0.5)
    except Exception as exc:
        log.warning("VIZ-06: couldn't overlay polygons (%s)", exc)

    # Plot points coloured by cluster
    for c, color in enumerate(CLUSTER_PALETTE):
        sub = locs[locs["cluster"] == c]
        if not sub.empty:
            ax.scatter(sub["longitude"], sub["latitude"],
                       c=color, label=f"Cluster {c}", s=18, alpha=0.6, edgecolor="none")
    unassigned = locs[locs["cluster"] == -1]
    if not unassigned.empty:
        ax.scatter(unassigned["longitude"], unassigned["latitude"],
                   c="lightgrey", label="Unassigned", s=10, alpha=0.4)

    # Police stations as black stars
    if not stations.empty:
        ax.scatter(stations["longitude"], stations["latitude"],
                   marker="*", c="black", s=160, label="Police Station", zorder=5,
                   edgecolor="white", linewidth=1)

    ax.set_title("Chicago Crime Hotspot Clusters (K-Means k=5)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    ax.set_aspect("equal", adjustable="datalim")
    return save_figure(fig, "VIZ_06_cluster_map")


if __name__ == "__main__":
    render()
