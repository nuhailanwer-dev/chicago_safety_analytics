"""Download the Crimes dataset (Socrata id ``ijzp-q8t2``).

Filtered at the API edge to the scope window from settings (2018–2024 by
default) so we never have to land 8M rows on disk.

The full schema lists ~22 columns; the blueprint identifies the 'key fields'
in §2.1. We select the union of key fields + all columns the ETL transform
will actually need.
"""
from __future__ import annotations

import csv
from pathlib import Path

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.download.socrata_client import paginate

log = get_logger(__name__)

DATASET_ID = "ijzp-q8t2"   # "Crimes - 2001 to Present"

# Columns we actually need downstream. Names are Socrata field codes (lower
# snake_case), NOT the CSV human-readable headers.
COLUMNS: tuple[str, ...] = (
    "id",
    "case_number",
    "date",
    "block",
    "iucr",
    "primary_type",
    "description",
    "location_description",
    "arrest",
    "domestic",
    "beat",
    "district",
    "ward",
    "community_area",
    "fbi_code",
    "x_coordinate",
    "y_coordinate",
    "year",
    "updated_on",
    "latitude",
    "longitude",
)

# Human-readable CSV header order — matches what the portal's "Export → CSV"
# button produces. ETL transforms expect this shape.
CSV_HEADERS: tuple[str, ...] = (
    "ID", "Case Number", "Date", "Block", "IUCR", "Primary Type",
    "Description", "Location Description", "Arrest", "Domestic",
    "Beat", "District", "Ward", "Community Area", "FBI Code",
    "X Coordinate", "Y Coordinate", "Year", "Updated On",
    "Latitude", "Longitude",
)


def download(output: Path | None = None) -> Path:
    """Pull crimes 2018..2024 (or env-overridden window) to ``data/raw/crimes_raw.csv``.

    Returns the output path.
    """
    out = output or (settings.paths.raw / "crimes_raw.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    where = f"year between {settings.scope_year_min} and {settings.scope_year_max}"
    log.info("Downloading crimes %d..%d -> %s", settings.scope_year_min, settings.scope_year_max, out)

    total = 0
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        for page_idx, page in enumerate(paginate(DATASET_ID, where=where, select=",".join(COLUMNS))):
            for row in page:
                writer.writerow([row.get(c, "") for c in COLUMNS])
            total += len(page)
            log.info("  page %d  cumulative=%d", page_idx + 1, total)

    log.info("Crimes download complete: %d rows", total)
    return out


if __name__ == "__main__":
    download()
