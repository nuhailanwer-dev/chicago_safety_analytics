"""Unit tests for the Socrata client — pure URL/header construction, no network."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from chicago_safety.download import socrata_client


def test_headers_include_token_when_set(monkeypatch):
    # `settings` is a frozen dataclass — replace the module reference instead
    # of mutating its attributes.
    monkeypatch.setattr(socrata_client, "settings",
                        SimpleNamespace(socrata_app_token="ABC123"))
    h = socrata_client._headers()
    assert h["X-App-Token"] == "ABC123"
    assert h["Accept"] == "application/json"


def test_headers_omit_token_when_unset(monkeypatch):
    monkeypatch.setattr(socrata_client, "settings",
                        SimpleNamespace(socrata_app_token=None))
    h = socrata_client._headers()
    assert "X-App-Token" not in h


def test_request_page_retries_on_rate_limit(monkeypatch):
    """A 429 should trigger backoff + retry, not crash."""
    calls = {"n": 0}

    class FakeResp:
        def __init__(self, status, payload=None):
            self.status_code = status
            self._payload = payload or []
        def raise_for_status(self):
            if self.status_code >= 400 and self.status_code != 429:
                raise RuntimeError(f"HTTP {self.status_code}")
        def json(self):
            return self._payload

    def fake_get(url, params=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResp(429)
        return FakeResp(200, [{"id": 1}])

    monkeypatch.setattr(socrata_client.requests, "get", fake_get)
    monkeypatch.setattr(socrata_client, "BACKOFF_SECONDS", 0.01)
    out = socrata_client._request_page("xxxx-yyyy", offset=0, where=None, select=None)
    assert out == [{"id": 1}]
    assert calls["n"] == 2


def test_paginate_stops_on_short_page(monkeypatch):
    pages = [[{"a": i} for i in range(socrata_client.PAGE_SIZE)],   # full page
             [{"a": "last"}]]                                       # short — terminal
    monkeypatch.setattr(
        socrata_client, "_request_page",
        lambda *a, **kw: pages.pop(0) if pages else [],
    )
    out = list(socrata_client.paginate("xxxx-yyyy"))
    assert len(out) == 2
    assert out[1] == [{"a": "last"}]


def test_paginate_stops_immediately_on_empty(monkeypatch):
    monkeypatch.setattr(socrata_client, "_request_page", lambda *a, **kw: [])
    out = list(socrata_client.paginate("xxxx-yyyy"))
    assert out == []
