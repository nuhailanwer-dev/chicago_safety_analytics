"""Unit tests for resumable pipeline orchestration."""
from __future__ import annotations

from pathlib import Path

from chicago_safety import orchestration


def test_raw_downloads_complete_checks_all_files(tmp_path: Path, monkeypatch) -> None:
    raw_files = (
        tmp_path / "crimes_raw.csv",
        tmp_path / "police_stations_raw.csv",
        tmp_path / "community_areas.geojson",
    )
    monkeypatch.setattr(orchestration, "RAW_FILES", raw_files)

    assert orchestration.raw_downloads_complete() is False

    for path in raw_files:
        path.write_text("ok")

    assert orchestration.raw_downloads_complete() is True


def test_reports_complete_requires_all_report_files(tmp_path: Path, monkeypatch) -> None:
    report_files = (
        tmp_path / "insights.json",
        tmp_path / "insights.md",
        tmp_path / "recommendations.md",
    )
    monkeypatch.setattr(orchestration, "REPORT_FILES", report_files)

    assert orchestration.reports_complete() is False

    for path in report_files:
        path.write_text("ok")

    assert orchestration.reports_complete() is True
