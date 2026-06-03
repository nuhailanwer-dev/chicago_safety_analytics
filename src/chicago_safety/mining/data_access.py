"""Shared SQL queries that pull mining-ready DataFrames out of the warehouse.

Each function returns a pandas DataFrame and is engine-agnostic — works against
both PostgreSQL and SQLite (we stick to vanilla ANSI SQL).
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine

from chicago_safety.config.logging_config import get_logger
from chicago_safety.db import get_engine

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# §5.2 — Classification feature frame
# ---------------------------------------------------------------------------
CLASSIFICATION_SQL = """
SELECT
    f.crime_id,
    f.crime_type_key,
    ct.severity_score,
    ct.is_violent,
    f.hour_of_day,
    t.is_weekend,
    t.season,
    l.district,
    l.community_area,
    f.distance_to_station,
    f.domestic,
    f.arrest_made
FROM fact_crime f
JOIN dim_time       t  ON f.time_key       = t.time_key
JOIN dim_location   l  ON f.location_key   = l.location_key
JOIN dim_crime_type ct ON f.crime_type_key = ct.crime_type_key
"""


def load_classification_frame(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    log.info("Loading classification feature frame")
    df = pd.read_sql(CLASSIFICATION_SQL, eng)
    log.info("  loaded %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# §5.3 — Clustering: per-community-area aggregates
# ---------------------------------------------------------------------------
CLUSTERING_SQL = """
SELECT
    l.community_area,
    COUNT(*)                                              AS total_crimes,
    AVG(CAST(ct.is_violent  AS REAL))                     AS pct_violent,
    AVG(CAST(f.domestic      AS REAL))                    AS pct_domestic,
    AVG(CASE WHEN f.time_of_day = 'Night' THEN 1.0 ELSE 0.0 END) AS pct_night_crimes,
    AVG(f.distance_to_station)                            AS avg_distance_to_station,
    AVG(CAST(f.arrest_made   AS REAL))                    AS arrest_rate
FROM fact_crime f
JOIN dim_location   l  ON f.location_key   = l.location_key
JOIN dim_crime_type ct ON f.crime_type_key = ct.crime_type_key
GROUP BY l.community_area
"""


def load_clustering_frame(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    log.info("Loading clustering aggregate frame")
    df = pd.read_sql(CLUSTERING_SQL, eng)
    log.info("  loaded %d community areas", len(df))
    return df


# ---------------------------------------------------------------------------
# §5.4 — Association rules: transactions = (district, week) -> crime types
# ---------------------------------------------------------------------------
ASSOCIATION_SQL = """
SELECT
    l.district,
    t.year,
    t.week_of_year,
    ct.primary_type
FROM fact_crime f
JOIN dim_time       t  ON f.time_key       = t.time_key
JOIN dim_location   l  ON f.location_key   = l.location_key
JOIN dim_crime_type ct ON f.crime_type_key = ct.crime_type_key
"""


def load_association_frame(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    log.info("Loading association rules frame")
    df = pd.read_sql(ASSOCIATION_SQL, eng)
    log.info("  loaded %d incident rows for basket construction", len(df))
    return df


# ---------------------------------------------------------------------------
# §5.5 — Regression: monthly per-district counts
# ---------------------------------------------------------------------------
REGRESSION_SQL = """
SELECT
    l.district,
    t.year,
    t.month,
    t.quarter,
    COUNT(*) AS crime_count
FROM fact_crime f
JOIN dim_time     t ON f.time_key     = t.time_key
JOIN dim_location l ON f.location_key = l.location_key
GROUP BY l.district, t.year, t.month, t.quarter
ORDER BY l.district, t.year, t.month
"""


def load_regression_frame(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    log.info("Loading regression monthly frame")
    df = pd.read_sql(REGRESSION_SQL, eng)
    log.info("  loaded %d (district, year, month) rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Auxiliary queries used by visualisations
# ---------------------------------------------------------------------------

MONTHLY_TREND_SQL = """
SELECT t.year, t.month, COUNT(*) AS crime_count
FROM fact_crime f
JOIN dim_time t ON f.time_key = t.time_key
GROUP BY t.year, t.month
ORDER BY t.year, t.month
"""

TOP_CRIME_TYPES_SQL = """
SELECT ct.primary_type, ct.severity_score, COUNT(*) AS cnt
FROM fact_crime f
JOIN dim_crime_type ct ON f.crime_type_key = ct.crime_type_key
GROUP BY ct.primary_type, ct.severity_score
ORDER BY cnt DESC
LIMIT 15
"""

HOUR_DAY_HEATMAP_SQL = """
SELECT f.hour_of_day, t.day_name, COUNT(*) AS cnt
FROM fact_crime f
JOIN dim_time t ON f.time_key = t.time_key
GROUP BY f.hour_of_day, t.day_name
"""

DISTRICT_SCATTER_SQL = """
SELECT
    l.district,
    COUNT(*) AS total,
    SUM(CAST(f.arrest_made AS REAL)) * 100.0 / COUNT(*) AS arrest_rate
FROM fact_crime f
JOIN dim_location l ON f.location_key = l.location_key
GROUP BY l.district
"""

ARREST_PROPORTION_SQL = """
SELECT f.arrest_made, COUNT(*) AS cnt
FROM fact_crime f
GROUP BY f.arrest_made
"""


def run_sql(sql: str, engine: Engine | None = None) -> pd.DataFrame:
    """Tiny helper for ad-hoc viz queries."""
    return pd.read_sql(sql, engine or get_engine())
