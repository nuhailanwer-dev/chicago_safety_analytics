-- §4.2 — Dimension: Calendar / Time
-- One row per distinct calendar date 2018-01-01..2024-12-31 (~2557 rows).

DROP TABLE IF EXISTS dim_time CASCADE;

CREATE TABLE dim_time (
    time_key       SERIAL PRIMARY KEY,
    full_date      DATE NOT NULL,
    year           SMALLINT NOT NULL,
    quarter        SMALLINT NOT NULL,   -- 1..4
    month          SMALLINT NOT NULL,   -- 1..12
    month_name     VARCHAR(10) NOT NULL,
    week_of_year   SMALLINT NOT NULL,
    day_of_month   SMALLINT NOT NULL,
    day_of_week    SMALLINT NOT NULL,   -- 0=Mon..6=Sun
    day_name       VARCHAR(10) NOT NULL,
    is_weekend     BOOLEAN NOT NULL,
    season         VARCHAR(10) NOT NULL
);
