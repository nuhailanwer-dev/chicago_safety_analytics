"""§3.1.1 — Extract Crimes from raw CSV into staging Parquet.

Mirrors the snippet in the blueprint verbatim, plus:
* respects the scope window (defensive — Socrata download is already filtered),
* writes columnar Parquet (~7x size reduction, ~10x faster reads downstream),
* logs row counts.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


def extract(
    raw_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    raw = raw_path or (settings.paths.raw / "crimes_raw.csv")
    out = out_path or (settings.paths.staging / "crimes_staging.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info("Extracting crimes from %s", raw)
    df = pd.read_csv(raw, low_memory=False)
    log.info("  raw rows: %d", len(df))

    # Defensive — even though Socrata already filtered.
    if "Year" in df.columns:
        df = df[df["Year"].between(settings.scope_year_min, settings.scope_year_max)]
        log.info("  after scope filter (%d..%d): %d",
                 settings.scope_year_min, settings.scope_year_max, len(df))

    df.to_parquet(out, index=False)
    log.info("  wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


if __name__ == "__main__":
    extract()
