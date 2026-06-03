"""Run all three Step 2 downloads in sequence."""
from __future__ import annotations

from chicago_safety.config.logging_config import get_logger
from chicago_safety.download import download_crimes, download_geo, download_stations

log = get_logger(__name__)


def run_all() -> None:
    log.info("=== STEP 2 — DATA COLLECTION ===")
    download_crimes.download()
    download_stations.download()
    download_geo.download()
    log.info("All raw datasets downloaded.")


if __name__ == "__main__":
    run_all()
