"""Resumable end-to-end pipeline orchestration."""
from __future__ import annotations

from importlib import import_module
from dataclasses import dataclass

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)

RAW_FILES = (
    settings.paths.raw / "crimes_raw.csv",
    settings.paths.raw / "police_stations_raw.csv",
    settings.paths.raw / "community_areas.geojson",
)

FIGURE_FILES = tuple(settings.paths.figures / f"VIZ_{i:02d}_{name}.png" for i, name in (
    (1, "crime_trends"),
    (2, "top_crime_types"),
    (3, "heatmap"),
    (4, "district_scatter"),
    (5, "arrest_pie"),
    (6, "cluster_map"),
    (7, "cluster_profiles"),
    (8, "assoc_lift_matrix"),
    (9, "forecast_vs_actual"),
    (10, "feature_importance"),
))

REPORT_FILES = (
    settings.paths.reports / "insights.json",
    settings.paths.reports / "insights.md",
    settings.paths.reports / "recommendations.md",
)


@dataclass(frozen=True)
class PipelineStatus:
    download_complete: bool
    etl_complete: bool
    classification_complete: bool
    clustering_complete: bool
    association_complete: bool
    regression_complete: bool
    viz_complete: bool
    reports_complete: bool


def _all_exist(paths: tuple) -> bool:
    return all(path.exists() for path in paths)


def raw_downloads_complete() -> bool:
    return _all_exist(RAW_FILES)


def etl_complete() -> bool:
    try:
        from chicago_safety.etl.load import quick_sanity_counts
        counts = quick_sanity_counts()
    except Exception:
        return False
    required = ("dim_time", "dim_location", "dim_crime_type", "dim_station", "dim_arrest", "fact_crime")
    if not all(table in counts for table in required):
        return False
    return counts["fact_crime"] > 0 and all(counts[table] > 0 for table in required[:-1])


def classification_complete() -> bool:
    return _all_exist((
        settings.paths.models / "classification.joblib",
        settings.paths.models / "classification_metrics.json",
    ))


def clustering_complete() -> bool:
    return _all_exist((
        settings.paths.models / "clustering.joblib",
        settings.paths.models / "clustering_metrics.json",
        settings.paths.models / "clustering_assignments.parquet",
    ))


def association_complete() -> bool:
    return _all_exist((
        settings.paths.models / "association_rules.parquet",
        settings.paths.models / "association_frequent_itemsets.parquet",
        settings.paths.models / "association_metrics.json",
    ))


def regression_complete() -> bool:
    return _all_exist((
        settings.paths.models / "regression.joblib",
        settings.paths.models / "regression_metrics.json",
        settings.paths.models / "regression_predictions.parquet",
    ))


def viz_complete() -> bool:
    return _all_exist(FIGURE_FILES)


def reports_complete() -> bool:
    return _all_exist(REPORT_FILES)


def pipeline_status() -> PipelineStatus:
    return PipelineStatus(
        download_complete=raw_downloads_complete(),
        etl_complete=etl_complete(),
        classification_complete=classification_complete(),
        clustering_complete=clustering_complete(),
        association_complete=association_complete(),
        regression_complete=regression_complete(),
        viz_complete=viz_complete(),
        reports_complete=reports_complete(),
    )


def run_all() -> None:
    """Run only the parts of the pipeline that are missing."""
    log.info("--- Chicago Safety Analytics: resumable pipeline ---")

    etl_refreshed = False

    if not raw_downloads_complete():
        from chicago_safety.download import run_all as download_run
        log.info("Step 2 incomplete; downloading raw datasets.")
        download_run.run_all()
    else:
        log.info("Step 2 already complete; skipping download.")

    if not raw_downloads_complete() or not etl_complete():
        from chicago_safety.etl.pipeline import run as etl_run
        log.info("Step 3 incomplete; running ETL.")
        etl_run(if_exists="replace")
        etl_refreshed = True
    else:
        log.info("Step 3 already complete; skipping ETL.")

    model_steps = (
        ("classification", classification_complete, "chicago_safety.mining.classification"),
        ("clustering", clustering_complete, "chicago_safety.mining.clustering"),
        ("association", association_complete, "chicago_safety.mining.association"),
        ("regression", regression_complete, "chicago_safety.mining.regression"),
    )
    models_refreshed = False
    for _name, is_complete, module_path in model_steps:
        if etl_refreshed or not is_complete():
            if not models_refreshed:
                log.info("Step 5 incomplete; training missing mining models.")
            import_module(module_path).train()
            models_refreshed = True
    if not models_refreshed:
        log.info("Step 5 already complete; skipping mining.")
    else:
        log.info("Step 5 refreshed.")

    viz_refreshed = etl_refreshed or models_refreshed
    if viz_refreshed or not viz_complete():
        from chicago_safety.viz.render_all import render_all
        log.info("Step 6 incomplete; rendering charts.")
        render_all()
    else:
        log.info("Step 6 already complete; skipping visualisations.")

    if etl_refreshed or models_refreshed or not reports_complete():
        from chicago_safety.reporting import insights, recommendations
        log.info("Step 7 incomplete; writing reports.")
        insights.write_report()
        recommendations.write_report()
    else:
        log.info("Step 7 already complete; skipping reports.")

    log.info("Pipeline finished.")
