"""Render every chart in the blueprint inventory (§6.1)."""
from __future__ import annotations

from pathlib import Path

from chicago_safety.config.logging_config import get_logger
from chicago_safety.viz import (
    viz_01_monthly_trend,
    viz_02_top_crime_types,
    viz_03_hour_day_heatmap,
    viz_04_district_scatter,
    viz_05_arrest_pie,
    viz_06_cluster_map,
    viz_07_cluster_profiles,
    viz_08_assoc_lift_matrix,
    viz_09_forecast_vs_actual,
    viz_10_feature_importance,
)

log = get_logger(__name__)

ALL_RENDERERS = (
    viz_01_monthly_trend,
    viz_02_top_crime_types,
    viz_03_hour_day_heatmap,
    viz_04_district_scatter,
    viz_05_arrest_pie,
    viz_06_cluster_map,
    viz_07_cluster_profiles,
    viz_08_assoc_lift_matrix,
    viz_09_forecast_vs_actual,
    viz_10_feature_importance,
)


def render_all() -> list[Path]:
    log.info("=== STEP 6 — VISUALISATION ===")
    out: list[Path] = []
    for mod in ALL_RENDERERS:
        name = mod.__name__.split(".")[-1]
        try:
            path = mod.render()
            out.append(path)
        except Exception as exc:                       # never let one chart break the run
            log.exception("%s failed: %s", name, exc)
    log.info("Rendered %d/%d charts", len(out), len(ALL_RENDERERS))
    return out


if __name__ == "__main__":
    render_all()
