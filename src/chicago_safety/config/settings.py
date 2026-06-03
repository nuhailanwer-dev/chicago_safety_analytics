"""Central configuration.

Reads `.env` if present, exposes a frozen `settings` object the rest of the
package imports.  Paths are resolved relative to the project root so the
package is portable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = three levels above this file:
#   src/chicago_safety/config/settings.py  ->  src/chicago_safety/config  ->
#   src/chicago_safety  ->  src  ->  <project root>
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load .env once at import time (idempotent, no error if missing).
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name)
    return val if val not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw is not None else default


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    raw: Path = PROJECT_ROOT / "data" / "raw"
    staging: Path = PROJECT_ROOT / "data" / "staging"
    outputs: Path = PROJECT_ROOT / "data" / "outputs"
    figures: Path = PROJECT_ROOT / "data" / "outputs" / "figures"
    models: Path = PROJECT_ROOT / "data" / "outputs" / "models"
    reports: Path = PROJECT_ROOT / "data" / "outputs" / "reports"
    ddl: Path = PROJECT_ROOT / "src" / "chicago_safety" / "warehouse" / "ddl"
    config: Path = PROJECT_ROOT / "src" / "chicago_safety" / "config"

    def ensure(self) -> None:
        """Create all writable dirs if missing. Safe to call repeatedly."""
        for p in (self.raw, self.staging, self.figures, self.models, self.reports):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)

    # Blueprint §2.3 scope filter
    scope_year_min: int = field(default_factory=lambda: _env_int("SCOPE_YEAR_MIN", 2018))
    scope_year_max: int = field(default_factory=lambda: _env_int("SCOPE_YEAR_MAX", 2024))

    # Database — auto-dialect via URL prefix
    db_url: str = field(
        default_factory=lambda: _env(
            "CHICAGO_DB_URL",
            f"sqlite:///{(PROJECT_ROOT / 'data' / 'chicago_safety_dw.sqlite').resolve().as_posix()}",
        )
    )

    # Socrata
    socrata_app_token: str | None = field(default_factory=lambda: _env("SOCRATA_APP_TOKEN"))

    # Logging
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    # Random state used across mining modules — single source of truth
    random_state: int = 42

    @property
    def db_dialect(self) -> str:
        """'postgresql' | 'sqlite' | other — derived from db_url."""
        return self.db_url.split(":", 1)[0].split("+", 1)[0]


# Singleton — import this everywhere
settings = Settings()
settings.paths.ensure()


# ----- Severity lookup (blueprint §3.2.3) -----

_SEVERITY_CACHE: dict[str, int] | None = None


def severity_lookup() -> dict[str, int]:
    """Map Primary Type -> ordinal severity 1..5. Cached after first call."""
    global _SEVERITY_CACHE
    if _SEVERITY_CACHE is None:
        path = settings.paths.config / "severity_lookup.yaml"
        with path.open() as f:
            data = yaml.safe_load(f)
        # YAML is grouped by severity bucket -> list of primary types
        flat: dict[str, int] = {}
        for sev, types in data["severity"].items():
            for t in types:
                flat[t.upper()] = int(sev)
        _SEVERITY_CACHE = flat
    return _SEVERITY_CACHE


def is_violent_lookup() -> set[str]:
    """Primary Types classified as violent (used for dim_crime_type.is_violent)."""
    path = settings.paths.config / "severity_lookup.yaml"
    with path.open() as f:
        data = yaml.safe_load(f)
    return {t.upper() for t in data.get("violent_types", [])}
