-- §4.2 — Dimension: Police Station / District

DROP TABLE IF EXISTS dim_station CASCADE;

CREATE TABLE dim_station (
    station_key     SERIAL PRIMARY KEY,
    district        VARCHAR(4) NOT NULL,
    station_name    VARCHAR(80),
    address         VARCHAR(120),
    city            VARCHAR(40) DEFAULT 'Chicago',
    latitude        DECIMAL(10,7),
    longitude       DECIMAL(10,7),
    phone           VARCHAR(20)
);
