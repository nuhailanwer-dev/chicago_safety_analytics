"""SQLAlchemy engine factory + DDL portability shim.

The blueprint specifies PostgreSQL; we additionally support SQLite (auto-detected
by URL prefix) so the warehouse is testable in CI without a Postgres server.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine.url import make_url

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


def _normalize_sqlite_url(url: str) -> str:
    """Make sqlite URLs resilient to the current working directory.

    If the user provides a relative path (common in env vars like
    `sqlite:///./data/foo.sqlite`), SQLAlchemy/SQLite interpret it relative to
    the *process* CWD. Our pipeline is often run from `scripts/`, so that turns
    into `scripts/data/...` and can fail with "unable to open database file".

    We resolve any relative sqlite database path against the project root and
    ensure the parent directory exists.
    """
    try:
        u = make_url(url)
    except Exception:
        return url

    if u.get_backend_name() != "sqlite":
        return url

    db = u.database
    if not db or db == ":memory:":
        return url

    p = Path(db)
    if not p.is_absolute():
        p = (settings.paths.root / p).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        u = u.set(database=p.as_posix())
        return str(u)

    # Absolute path: still make sure parent exists to avoid "unable to open".
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return url


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    """Return a (cached) SQLAlchemy engine for the configured DB.

    PostgreSQL uses defaults. SQLite turns on foreign keys (off by default).
    """
    target = _normalize_sqlite_url(url or settings.db_url)
    log.info("Connecting to %s", _redact(target))
    eng = create_engine(target, future=True)

    if eng.dialect.name == "sqlite":
        # SQLite ships with FK enforcement OFF by default — turn it on for
        # warehouse integrity to match PostgreSQL behaviour.
        @event.listens_for(eng, "connect")
        def _enable_fk(dbapi_conn, _):  # noqa: ANN001
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return eng


def _redact(url: str) -> str:
    """Strip password from URL for safe logging."""
    return re.sub(r"://([^:]+):[^@]*@", r"://\1:***@", url)


# ---- DDL portability ---------------------------------------------------------
#
# The DDL files in warehouse/ddl/ are written in PostgreSQL dialect (SERIAL,
# BOOLEAN, etc). When running against SQLite we translate just enough to make
# them execute — a deliberate, small adapter rather than dragging in alembic.
#
# We rely on SQLAlchemy's `INTEGER PRIMARY KEY` autoincrement semantics for
# SQLite — that's the canonical replacement for SERIAL.


_TRANSLATIONS_SQLITE: tuple[tuple[re.Pattern[str], str], ...] = (
    # SERIAL PRIMARY KEY -> INTEGER PRIMARY KEY AUTOINCREMENT
    (re.compile(r"\bSERIAL\s+PRIMARY\s+KEY\b", re.I), "INTEGER PRIMARY KEY AUTOINCREMENT"),
    (re.compile(r"\bBIGSERIAL\s+PRIMARY\s+KEY\b", re.I), "INTEGER PRIMARY KEY AUTOINCREMENT"),
    # SMALLINT/BIGINT exist in SQLite but they collapse to INTEGER affinity —
    # leave them alone, SQLite accepts the keywords.
    # DECIMAL(p,s) -> NUMERIC (SQLite NUMERIC affinity)
    (re.compile(r"\bDECIMAL\s*\(\s*\d+\s*,\s*\d+\s*\)", re.I), "NUMERIC"),
    # BOOLEAN — SQLite accepts the keyword via INTEGER affinity; keep as-is.
    # CHAR(n) is fine in SQLite (TEXT affinity).
)


def translate_ddl(sql: str, dialect: str) -> str:
    """Translate Postgres-flavoured DDL for the target dialect, if needed."""
    if dialect == "postgresql":
        return sql
    if dialect == "sqlite":
        out = sql
        for pat, repl in _TRANSLATIONS_SQLITE:
            out = pat.sub(repl, out)
        return out
    log.warning("Unrecognised dialect %r; running DDL unmodified.", dialect)
    return sql


def execute_ddl(engine: Engine, sql: str) -> None:
    """Execute (possibly multi-statement) DDL, splitting on ';' boundaries.

    SQLAlchemy 2.x autocommit-DDL requires explicit transaction management;
    we wrap in a single transaction so a mid-file failure rolls back cleanly.
    Single-line `--` comments are stripped before splitting so a comment at
    the top of a statement doesn't cause the statement to be dropped.
    """
    translated = translate_ddl(sql, engine.dialect.name)
    # Strip `-- comment` lines first; preserve everything else verbatim.
    cleaned = "\n".join(
        line for line in translated.splitlines()
        if not line.lstrip().startswith("--")
    )
    with engine.begin() as conn:
        _execute_statements(conn, cleaned)


def execute_ddl_on_connection(conn, sql: str, dialect: str) -> None:
    """Execute DDL on an existing connection.

    This is useful when the caller needs to wrap a whole schema rebuild in a
    single transaction or toggle connection-level pragmas first.
    """
    translated = translate_ddl(sql, dialect)
    cleaned = "\n".join(
        line for line in translated.splitlines()
        if not line.lstrip().startswith("--")
    )
    _execute_statements(conn, cleaned)


def _execute_statements(conn, cleaned_sql: str) -> None:
    statements = [s.strip() for s in cleaned_sql.split(";") if s.strip()]
    for stmt in statements:
        conn.execute(text(stmt))
