"""Unit tests for warehouse schema creation + dialect portability."""
from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from chicago_safety.db import execute_ddl, translate_ddl
from chicago_safety.warehouse.schema import create_indexes, create_schema


@pytest.fixture
def sqlite_engine(tmp_path: Path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'wh.sqlite').as_posix()}")
    yield eng
    eng.dispose()


def test_translate_ddl_swaps_serial_for_sqlite():
    sql = "CREATE TABLE x (k SERIAL PRIMARY KEY, n INT);"
    out = translate_ddl(sql, "sqlite")
    assert "INTEGER PRIMARY KEY AUTOINCREMENT" in out
    assert "SERIAL" not in out


def test_translate_ddl_passes_through_postgres():
    sql = "CREATE TABLE x (k SERIAL PRIMARY KEY);"
    assert translate_ddl(sql, "postgresql") == sql


def test_translate_ddl_decimal_to_numeric_on_sqlite():
    sql = "CREATE TABLE x (v DECIMAL(10,3));"
    assert "NUMERIC" in translate_ddl(sql, "sqlite")


def test_create_schema_makes_all_six_tables(sqlite_engine):
    create_schema(sqlite_engine)
    insp = inspect(sqlite_engine)
    tables = set(insp.get_table_names())
    assert {"dim_time", "dim_location", "dim_crime_type",
            "dim_station", "dim_arrest", "fact_crime"}.issubset(tables)


def test_create_schema_can_rebuild_existing_sqlite_schema(sqlite_engine):
    create_schema(sqlite_engine)
    create_schema(sqlite_engine)
    insp = inspect(sqlite_engine)
    tables = set(insp.get_table_names())
    assert {"dim_time", "dim_location", "dim_crime_type",
            "dim_station", "dim_arrest", "fact_crime"}.issubset(tables)


def test_fact_table_has_expected_columns(sqlite_engine):
    create_schema(sqlite_engine)
    insp = inspect(sqlite_engine)
    cols = {c["name"] for c in insp.get_columns("fact_crime")}
    assert {"crime_id", "time_key", "location_key", "crime_type_key",
            "station_key", "hour_of_day", "time_of_day", "arrest_made",
            "domestic", "distance_to_station", "crime_count"}.issubset(cols)


def test_create_indexes_runs_clean(sqlite_engine):
    create_schema(sqlite_engine)
    create_indexes(sqlite_engine)
    insp = inspect(sqlite_engine)
    idx_names = {i["name"] for i in insp.get_indexes("fact_crime")}
    assert any("idx_fc" in n for n in idx_names)


def test_execute_ddl_runs_multi_statement_with_comments(sqlite_engine):
    sql = """
    -- a comment line
    CREATE TABLE foo (id INTEGER PRIMARY KEY);
    CREATE TABLE bar (id INTEGER PRIMARY KEY);
    """
    execute_ddl(sqlite_engine, sql)
    insp = inspect(sqlite_engine)
    assert {"foo", "bar"}.issubset(set(insp.get_table_names()))


def test_sqlite_fk_enforcement_is_on(sqlite_engine):
    """db.get_engine enables PRAGMA foreign_keys=ON; the warehouse should too."""
    from chicago_safety.db import get_engine
    get_engine.cache_clear()
    eng = get_engine(str(sqlite_engine.url))
    with eng.connect() as c:
        val = c.execute(text("PRAGMA foreign_keys")).scalar()
    assert val == 1
