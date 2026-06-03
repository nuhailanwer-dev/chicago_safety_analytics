"""§3.1.2 — Extract Police Stations from raw CSV into staging Parquet."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


def extract(raw_path: Path | None = None, out_path: Path | None = None) -> Path:
    raw = raw_path or (settings.paths.raw / "police_stations_raw.csv")
    out = out_path or (settings.paths.staging / "stations_staging.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info("Extracting stations from %s", raw)
    stations = pd.read_csv(raw)
    stations.to_parquet(out, index=False)
    log.info("  %d stations -> %s", len(stations), out)
    return out


if __name__ == "__main__":
    extract()
