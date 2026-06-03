-- §4.3 — Fact: Crime Incidents
-- Grain: one row per reported crime incident (~1.8M rows after 2018-2024 filter).

DROP TABLE IF EXISTS fact_crime CASCADE;

CREATE TABLE fact_crime (
    crime_id            BIGINT PRIMARY KEY,    -- source 'ID'
    time_key            INT NOT NULL REFERENCES dim_time(time_key),
    location_key        INT NOT NULL REFERENCES dim_location(location_key),
    crime_type_key      INT NOT NULL REFERENCES dim_crime_type(crime_type_key),
    station_key         INT NOT NULL REFERENCES dim_station(station_key),
    -- Measures
    hour_of_day         SMALLINT NOT NULL,
    time_of_day         VARCHAR(12) NOT NULL,  -- Morning / Afternoon / Evening / Night
    arrest_made         BOOLEAN NOT NULL,
    domestic            BOOLEAN NOT NULL,
    distance_to_station DECIMAL(8,3),          -- km
    crime_count         SMALLINT DEFAULT 1     -- additive measure for SUM()
);
