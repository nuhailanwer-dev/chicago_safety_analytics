-- §4.2 — Dimension: Crime Type
-- One row per unique (IUCR, primary_type, description) combo (~400 rows).

DROP TABLE IF EXISTS dim_crime_type CASCADE;

CREATE TABLE dim_crime_type (
    crime_type_key  SERIAL PRIMARY KEY,
    iucr            CHAR(4) NOT NULL,
    primary_type    VARCHAR(60) NOT NULL,
    description     VARCHAR(100) NOT NULL,
    fbi_code        VARCHAR(10),
    is_violent      BOOLEAN NOT NULL DEFAULT FALSE,
    severity_score  SMALLINT NOT NULL   -- 1 (minor) .. 5 (violent felony)
);
