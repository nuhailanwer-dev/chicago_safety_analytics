# Chicago Public Safety Analytics — DW & DM Pipeline

Reference implementation of the **DW_DM_Project_Blueprint v1.0** (May 2026).
Crime Intelligence · Police Allocation · Trend Forecasting.

Data source: [City of Chicago Open Data Portal](https://data.cityofchicago.org) — Public Safety category.

---

## Repository → Blueprint Step Mapping

| Blueprint Step | Code Location |
|---|---|
| §2 Data Collection | `src/chicago_safety/download/` |
| §3.1 Extract | `src/chicago_safety/etl/extract_*.py` |
| §3.2 Transform | `src/chicago_safety/etl/transform.py`, `features.py` |
| §3.3 Load | `src/chicago_safety/etl/load.py` |
| §4 Warehouse Schema (DDL) | `src/chicago_safety/warehouse/ddl/*.sql` + `schema.py` |
| §4 Dimension Builders | `src/chicago_safety/warehouse/dimensions.py` |
| §5.2 Classification | `src/chicago_safety/mining/classification.py` |
| §5.3 Clustering | `src/chicago_safety/mining/clustering.py` |
| §5.4 Association Rules | `src/chicago_safety/mining/association.py` |
| §5.5 Regression / Forecast | `src/chicago_safety/mining/regression.py` |
| §6 Visualisations (10 charts) | `src/chicago_safety/viz/viz_01..10_*.py` |
| §7 Insights & Recommendations | `src/chicago_safety/reporting/` |

---

## Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env       # edit if you have a Socrata token or want PostgreSQL

# 3. Run everything end-to-end (download → ETL → warehouse → mining → viz → report)
chicago-safety run-all

# Or run steps individually:
chicago-safety download    # §2  – pull from Socrata into data/raw/
chicago-safety etl         # §3  – extract → transform → load to warehouse
chicago-safety warehouse   # §4  – build star schema + indexes
chicago-safety mine        # §5  – train all 4 mining models
chicago-safety visualize   # §6  – render all 10 charts
chicago-safety report      # §7  – produce insights table + recommendations
```

## Database — auto-detected

The connection string in `CHICAGO_DB_URL` drives the dialect:

* `postgresql://...` → uses PostgreSQL (blueprint default, `psycopg2`).
* `sqlite:///...`    → uses SQLite (zero-setup, great for CI/local dev).

DDL is generated portably; PG-only features (`SERIAL`) are translated to SQLite (`INTEGER PRIMARY KEY AUTOINCREMENT`) automatically by `warehouse/schema.py`.

## Tests

```bash
pytest                     # everything
pytest tests/unit          # unit tests only
pytest tests/evals -m eval # model performance gates (AUC, R², silhouette, etc.)
pytest tests/integration   # end-to-end on synthetic data
```

Model performance gates (in `tests/evals/`) act as a CI guard against silent
regression — e.g. if a future change drops classifier AUC below 0.70, the
build fails.

## Project layout

```
chicago_safety_analytics/
├── config/                  # settings, severity lookup, logging
├── data/
│   ├── raw/                 # downloaded CSV/GeoJSON (gitignored)
│   ├── staging/             # parquet/gpkg between ETL phases (gitignored)
│   └── outputs/
│       ├── figures/         # VIZ_01..10 PNGs @ 300dpi
│       ├── models/          # pickled sklearn artefacts
│       └── reports/         # insights table, recommendations.md
├── src/chicago_safety/
│   ├── db.py
│   ├── cli.py
│   ├── download/            # §2
│   ├── etl/                 # §3
│   ├── warehouse/           # §4
│   ├── mining/              # §5
│   ├── viz/                 # §6
│   └── reporting/           # §7
├── tests/
│   ├── unit/                # per-module unit tests
│   ├── integration/         # end-to-end smoke test
│   ├── evals/               # model performance gates
│   └── fixtures/            # synthetic data generator
├── scripts/
│   └── run_all.py           # alternate orchestrator (no Click)
└── pyproject.toml
```

## Notes on the blueprint

* §2.3 scope filter (2018–2024) is applied at the EXTRACT stage to keep the
  warehouse below ~2M rows. Override via `SCOPE_YEAR_MIN` / `SCOPE_YEAR_MAX`.
* §3.2.3 `crime_severity` lookup lives in `config/severity_lookup.yaml` —
  edit there, not in code.
* §4 schema is strict-star. The design-note variant (snowflaked `dim_location` ->
  `dim_community_area`) is documented in `src/chicago_safety/warehouse/README.md`.
* `if_exists='replace'` is used during dev (blueprint §3.3.2). The loader has
  an `--append` flag for switching to incremental once schema is final.
