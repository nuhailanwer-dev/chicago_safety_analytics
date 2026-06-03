"""Download the Community Area boundaries (Socrata id ``igwz-8jzy``) as GeoJSON.

Note: this dataset is published as a *spatial* resource — the GeoJSON export
is exposed via the .geojson endpoint, not the .json endpoint, so we make a
direct HTTP call rather than using the paginated SODA client.
"""
from __future__ import annotations

from pathlib import Path

import requests

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)

URL = "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"


def download(output: Path | None = None) -> Path:
    out = output or (settings.paths.raw / "community_areas.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)

    headers = {}
    if settings.socrata_app_token:
        headers["X-App-Token"] = settings.socrata_app_token

    log.info("Downloading community area boundaries -> %s", out)
    r = requests.get(URL, headers=headers, timeout=120)
    r.raise_for_status()
    out.write_bytes(r.content)
    log.info("Geo download complete: %d bytes", len(r.content))
    return out


if __name__ == "__main__":
    download()
