# Warehouse — Star Schema (Blueprint §4)

## Fact

| Table | Grain |
|---|---|
| `fact_crime` | One row per reported crime incident |

## Dimensions

| Table | Description |
|---|---|
| `dim_time` | One row per calendar date (2018–2024) |
| `dim_location` | Unique (district, ward, community_area, block) combos |
| `dim_crime_type` | Unique (IUCR, primary_type, description, severity) combos |
| `dim_station` | One row per police station / district |
| `dim_arrest` | Degenerate 2-row dimension (Arrest=Y / N) |

## ER diagram (conceptual)

```
            dim_time         dim_location
                \                /
                 \              /
                  +-> fact_crime <-+
                 /                  \
                /                    \
        dim_crime_type           dim_station

                  ^
                  |
              dim_arrest  (degenerate via fact.arrest_made bool)
```

## Why strict-star (not snowflake)?

The blueprint §4.4 design note: snowflake is supported as an option. If the
rubric mandates snowflake, split `dim_location` by extracting a new
`dim_community_area(community_area_key, community_area, community_name)` table
and replace those two columns in `dim_location` with `community_area_key`.

We default to strict-star because:

1. Analytical queries (Step 5 mining + Step 6 visualisations) join the fact
   table heavily — every extra hop costs roughly an order of magnitude on
   modest hardware.
2. The total dimension size (~15k location rows × narrow VARCHARs) is small
   enough that redundancy is cheap.
3. The blueprint's explicit “No snowflaking is applied to keep query joins
   minimal” (§4 opening paragraph) is followed verbatim.

## Indexes (§4.4)

All four FK columns on `fact_crime` are indexed plus `dim_location.district`.
Created **after** bulk load — per blueprint §3.3.2 — because B-tree builds
are dramatically faster on already-sorted data than incremental on inserts.

## PostgreSQL vs SQLite

The DDL files are written in PG dialect. The `schema.py` executor translates
to SQLite when the connection URL begins with `sqlite:`:

| PG | SQLite |
|---|---|
| `SERIAL PRIMARY KEY` | `INTEGER PRIMARY KEY AUTOINCREMENT` |
| `BIGSERIAL PRIMARY KEY` | `INTEGER PRIMARY KEY AUTOINCREMENT` |
| `DECIMAL(p,s)` | `NUMERIC` (affinity) |
| `DROP TABLE … CASCADE` | `DROP TABLE` (FK cascade via PRAGMA) |

Foreign-key enforcement is enabled on SQLite via `PRAGMA foreign_keys=ON` set
by the engine factory.
