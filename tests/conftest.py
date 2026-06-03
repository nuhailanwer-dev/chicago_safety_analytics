"""Shared pytest fixtures.

Strategy: each test that needs warehouse data gets a freshly-loaded SQLite
warehouse, scoped to ``session`` so the slow part runs once.

To keep tests fast we also override ``settings.paths.*`` to point at a
temporary directory created in :func:`tmp_outputs_dir`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import pandas as pd
import pytest
from sqlalchemy import Engine, create_engine

# Make tests/ imports work without `pip install -e .`
ROOT = Path(__file__).resolve().parent.parent
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# These imports must come after the path mutation above
from chicago_safety.config.settings import settings              # noqa: E402
from chicago_safety.db import get_engine                         # noqa: E402
from chicago_safety.etl.transform import transform_crimes        # noqa: E402
from chicago_safety.etl.load import (                            # noqa: E402
    build_dim_arrest, build_dim_crime_type, build_dim_location,
    build_dim_station, build_dim_time, build_fact_crime,
    load_to_warehouse,
)
from tests.fixtures.synthetic import SyntheticBundle, make_bundle  # noqa: E402


# ---------------------------------------------------------------------------
# Output directory isolation
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session", autouse=True)
def tmp_outputs_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Redirect all `settings.paths.*` writable dirs to a tmp location."""
    base = tmp_path_factory.mktemp("chicago_outputs")
    object.__setattr__(settings.paths, "raw",     base / "raw")
    object.__setattr__(settings.paths, "staging", base / "staging")
    object.__setattr__(settings.paths, "outputs", base / "outputs")
    object.__setattr__(settings.paths, "figures", base / "outputs" / "figures")
    object.__setattr__(settings.paths, "models",  base / "outputs" / "models")
    object.__setattr__(settings.paths, "reports", base / "outputs" / "reports")
    settings.paths.ensure()
    yield base


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def synthetic_bundle() -> SyntheticBundle:
    """Realistic-shaped Chicago crime + stations + community-area data."""
    return make_bundle(n=5_000, seed=42)


@pytest.fixture(scope="session")
def transformed_crimes(synthetic_bundle: SyntheticBundle) -> pd.DataFrame:
    """Synthetic crimes after passing through the §3.2 transforms."""
    return transform_crimes(synthetic_bundle.crimes, stations=synthetic_bundle.stations)


# ---------------------------------------------------------------------------
# Warehouse engines
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def loaded_engine(
    synthetic_bundle: SyntheticBundle,
    transformed_crimes: pd.DataFrame,
    tmp_outputs_dir: Path,
) -> Engine:
    """A file-backed SQLite warehouse loaded with the synthetic data.

    File-backed (not :memory:) because some test functions need to open
    independent connections concurrently, which `:memory:` doesn't share.
    """
    db_file = tmp_outputs_dir / "test_dw.sqlite"
    if db_file.exists():
        db_file.unlink()
    url = f"sqlite:///{db_file.as_posix()}"

    # Re-route the settings.db_url so the rest of the code finds this DB
    object.__setattr__(settings, "db_url", url)
    get_engine.cache_clear()              # bust the lru_cache from any earlier test
    eng = get_engine(url)

    dim_time       = build_dim_time(transformed_crimes)
    dim_location   = build_dim_location(transformed_crimes)
    dim_crime_type = build_dim_crime_type(transformed_crimes)
    dim_station    = build_dim_station(synthetic_bundle.stations)
    dim_arrest     = build_dim_arrest()
    fact           = build_fact_crime(
        transformed_crimes, dim_time, dim_location, dim_crime_type, dim_station
    )
    load_to_warehouse(
        dim_time, dim_location, dim_crime_type, dim_station, dim_arrest, fact,
        if_exists="replace", engine=eng,
    )
    return eng
