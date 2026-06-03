"""Executes the DDL files in ``ddl/`` against the configured engine.

Handles dialect translation (PG -> SQLite) via :func:`chicago_safety.db.execute_ddl`.
Also strips Postgres-only clauses (``CASCADE``, ``REFERENCES`` syntax differences)
that SQLite doesn't understand.
"""
from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import Engine

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.db import execute_ddl, execute_ddl_on_connection, get_engine

log = get_logger(__name__)

DDL_DIR = settings.paths.ddl
SCHEMA_FILES = (
    "01_dim_time.sql",
    "02_dim_location.sql",
    "03_dim_crime_type.sql",
    "04_dim_station.sql",
    "05_dim_arrest.sql",
    "06_fact_crime.sql",
)
INDEX_FILE = "07_indexes.sql"


def _strip_pg_only(sql: str, dialect: str) -> str:
    """Remove or rewrite PG-specific tokens for non-PG dialects."""
    if dialect == "postgresql":
        return sql
    if dialect == "sqlite":
        # `DROP TABLE ... CASCADE` -> `DROP TABLE` (SQLite drops cascade via FK PRAGMAs).
        sql = re.sub(r"\bCASCADE\b", "", sql, flags=re.I)
        # `DROP INDEX IF EXISTS x;` is valid in SQLite — leave alone.
    return sql


def _load_and_execute(engine: Engine, fname: str) -> None:
    path = DDL_DIR / fname
    sql = path.read_text()
    sql = _strip_pg_only(sql, engine.dialect.name)
    log.info("Running DDL: %s", fname)
    execute_ddl(engine, sql)


def create_schema(engine: Engine | None = None) -> None:
    """Create all dim/fact tables. Idempotent (DDL files use DROP IF EXISTS)."""
    eng = engine or get_engine()
    if eng.dialect.name == "sqlite":
        with eng.begin() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                for fname in SCHEMA_FILES:
                    path = DDL_DIR / fname
                    sql = path.read_text()
                    sql = _strip_pg_only(sql, eng.dialect.name)
                    log.info("Running DDL: %s", fname)
                    execute_ddl_on_connection(conn, sql, eng.dialect.name)
            finally:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")
    else:
        for fname in SCHEMA_FILES:
            _load_and_execute(eng, fname)
    log.info("Schema created on %s", eng.dialect.name)


def create_indexes(engine: Engine | None = None) -> None:
    eng = engine or get_engine()
    _load_and_execute(eng, INDEX_FILE)
    log.info("Indexes created on %s", eng.dialect.name)


def rebuild_all(engine: Engine | None = None) -> None:
    """Convenience: schema + indexes in one call."""
    eng = engine or get_engine()
    create_schema(eng)
    create_indexes(eng)


if __name__ == "__main__":
    rebuild_all()
