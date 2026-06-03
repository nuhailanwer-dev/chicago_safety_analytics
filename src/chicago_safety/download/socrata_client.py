"""Minimal Socrata SODA API client.

Implements the pagination pattern called out in blueprint §2.2:
    ``$limit=50000&$offset=N``

Uses an app token if `SOCRATA_APP_TOKEN` is set (raises the rate limit ceiling
from 1k/hr anonymous to higher tiers), but works without one.

We deliberately avoid the official `sodapy` dep — one fewer transitive package
to manage, and the SODA endpoints are simple HTTP+JSON.
"""
from __future__ import annotations

import time
from typing import Any, Iterator

import requests

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)

BASE_URL = "https://data.cityofchicago.org/resource"
PAGE_SIZE = 50_000           # blueprint-recommended
MAX_RETRIES = 3
BACKOFF_SECONDS = 2.0


class SocrataError(RuntimeError):
    """Raised when Socrata returns a non-recoverable error."""


def _headers() -> dict[str, str]:
    h = {"Accept": "application/json"}
    if settings.socrata_app_token:
        h["X-App-Token"] = settings.socrata_app_token
    return h


def _request_page(dataset_id: str, offset: int, where: str | None, select: str | None) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"$limit": PAGE_SIZE, "$offset": offset}
    if where:
        params["$where"] = where
    if select:
        params["$select"] = select

    url = f"{BASE_URL}/{dataset_id}.json"
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, params=params, headers=_headers(), timeout=120)
            if r.status_code == 429:
                wait = BACKOFF_SECONDS * attempt
                log.warning("Socrata rate-limited; sleeping %.1fs (attempt %d)", wait, attempt)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            log.warning("Socrata page fetch failed (attempt %d/%d): %s", attempt, MAX_RETRIES, exc)
            time.sleep(BACKOFF_SECONDS * attempt)
    raise SocrataError(f"Failed to fetch {dataset_id} offset={offset}: {last_err}")


def paginate(
    dataset_id: str,
    where: str | None = None,
    select: str | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Yield successive page-lists from a Socrata dataset.

    Stops when a page comes back shorter than `PAGE_SIZE` (terminal page).
    """
    offset = 0
    while True:
        page = _request_page(dataset_id, offset, where, select)
        if not page:
            return
        yield page
        if len(page) < PAGE_SIZE:
            return
        offset += PAGE_SIZE


def fetch_all(dataset_id: str, **kw: Any) -> list[dict[str, Any]]:
    """Convenience: realise the whole dataset in memory (small datasets only)."""
    out: list[dict[str, Any]] = []
    for page in paginate(dataset_id, **kw):
        out.extend(page)
    return out
