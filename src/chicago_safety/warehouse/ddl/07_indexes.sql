-- §4.4 — Performance Indexes
-- Built AFTER bulk load (blueprint §3.3.2).

DROP INDEX IF EXISTS idx_fc_time;
DROP INDEX IF EXISTS idx_fc_location;
DROP INDEX IF EXISTS idx_fc_type;
DROP INDEX IF EXISTS idx_fc_station;
DROP INDEX IF EXISTS idx_fc_year;
DROP INDEX IF EXISTS idx_loc_district;

CREATE INDEX idx_fc_time      ON fact_crime(time_key);
CREATE INDEX idx_fc_location  ON fact_crime(location_key);
CREATE INDEX idx_fc_type      ON fact_crime(crime_type_key);
CREATE INDEX idx_fc_station   ON fact_crime(station_key);
CREATE INDEX idx_fc_year      ON fact_crime(time_key);     -- joined to dim_time for year filter
CREATE INDEX idx_loc_district ON dim_location(district);
