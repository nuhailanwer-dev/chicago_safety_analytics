"""Download the Police Stations dataset (Socrata id ``z8bn-74gv``).

Small (~25 rows) — single page, no pagination needed.
"""
from __future__ import annotations

import csv
from pathlib import Path

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.download.socrata_client import fetch_all

log = get_logger(__name__)

DATASET_ID = "z8bn-74gv"

COLUMNS: tuple[str, ...] = (
    "district",
    "district_name",
    "address",
    "city",
    "state",
    "zip",
    "phone",
    "fax",
    "tty",
    "x_coordinate",
    "y_coordinate",
    "latitude",
    "longitude",
)

CSV_HEADERS: tuple[str, ...] = (
    "District", "District Name", "Address", "City", "State",
    "Zip", "Phone", "Fax", "Tty", "X Coordinate", "Y Coordinate",
    "Latitude", "Longitude",
)


def download(output: Path | None = None) -> Path:
    out = output or (settings.paths.raw / "police_stations_raw.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading police stations -> %s", out)

    rows = fetch_all(DATASET_ID, select=",".join(COLUMNS))
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        for r in rows:
            writer.writerow([r.get(c, "") for c in COLUMNS])

    log.info("Police stations download complete: %d rows", len(rows))
    return out


if __name__ == "__main__":
    download()
