"""CLI smoke tests — confirm every subcommand is wired and `--help` works."""
from __future__ import annotations

from click.testing import CliRunner

from chicago_safety.cli import main


EXPECTED_SUBCOMMANDS = {
    "download", "etl", "warehouse", "mine",
    "visualize", "report", "run-all", "info",
}


def test_top_level_help_runs():
    r = CliRunner().invoke(main, ["--help"])
    assert r.exit_code == 0
    for cmd in EXPECTED_SUBCOMMANDS:
        assert cmd in r.output


def test_each_subcommand_help_runs():
    runner = CliRunner()
    for cmd in EXPECTED_SUBCOMMANDS:
        r = runner.invoke(main, [cmd, "--help"])
        assert r.exit_code == 0, f"{cmd} --help failed: {r.output}"


def test_info_subcommand_prints_settings():
    r = CliRunner().invoke(main, ["info"])
    assert r.exit_code == 0
    assert "DB URL" in r.output
    assert "Scope years" in r.output
