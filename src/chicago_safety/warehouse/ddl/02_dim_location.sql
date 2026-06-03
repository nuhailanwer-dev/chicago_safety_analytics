-- §4.2 — Dimension: Geographic Location
-- One row per unique (district, ward, community_area, block).

DROP TABLE IF EXISTS dim_location CASCADE;

CREATE TABLE dim_location (
    location_key             SERIAL PRIMARY KEY,
    block                    VARCHAR(60),
    district                 VARCHAR(4),
    ward                     VARCHAR(4),
    community_area           VARCHAR(4),
    community_name           VARCHAR(60),
    location_desc            VARCHAR(80),
    latitude                 DECIMAL(10,7),
    longitude                DECIMAL(10,7),
    nearest_station_district VARCHAR(4)
);
