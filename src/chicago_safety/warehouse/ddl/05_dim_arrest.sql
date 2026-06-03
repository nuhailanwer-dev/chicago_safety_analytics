-- §4.1 — Degenerate dimension for Arrest flag (2 rows).
-- We promote the boolean to a proper dimension so reports can pivot cleanly
-- without leaking SQL CASE expressions into BI layer code.

DROP TABLE IF EXISTS dim_arrest CASCADE;

CREATE TABLE dim_arrest (
    arrest_key   SERIAL PRIMARY KEY,
    arrest_flag  BOOLEAN NOT NULL,
    arrest_label VARCHAR(12) NOT NULL
);
