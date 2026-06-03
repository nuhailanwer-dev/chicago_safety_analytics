"""Click CLI: ``chicago-safety <subcommand>``.

Subcommands map to blueprint steps:
    download   §2  – pull raw datasets from Socrata
    etl        §3  – Extract -> Transform -> Load
    warehouse  §4  – (re)build star-schema DDL only
    mine       §5  – train all four mining models
    visualize  §6  – render the 10 charts
    report     §7  – emit insights table + recommendations
    run-all    end-to-end
"""
from __future__ import annotations

import click

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="chicago_safety")
def main() -> None:
    """Chicago Public Safety Analytics — DW & DM pipeline."""


# ---- Step 2 ----------------------------------------------------------------
@main.command()
def download() -> None:
    """§2 — Download raw datasets from the Chicago Open Data Portal."""
    from chicago_safety.download import run_all as dl_run
    dl_run.run_all()


# ---- Step 3 ----------------------------------------------------------------
@main.command()
@click.option("--mode", type=click.Choice(["replace", "append"]), default="replace",
              help="Warehouse write mode. Use 'append' for incremental loads.")
def etl(mode: str) -> None:
    """§3 — Run Extract → Transform → Load."""
    from chicago_safety.etl.pipeline import run as etl_run
    counts = etl_run(if_exists=mode)
    click.echo(f"Warehouse row counts: {counts}")


# ---- Step 4 ----------------------------------------------------------------
@main.command()
def warehouse() -> None:
    """§4 — Build (or rebuild) the star-schema tables and indexes."""
    from chicago_safety.warehouse.schema import rebuild_all
    rebuild_all()


# ---- Step 5 ----------------------------------------------------------------
@main.command()
@click.option("--only", type=click.Choice(
    ["all", "classification", "clustering", "association", "regression"]
), default="all")
def mine(only: str) -> None:
    """§5 — Train data-mining models."""
    if only in ("all", "classification"):
        from chicago_safety.mining.classification import train as t
        t()
    if only in ("all", "clustering"):
        from chicago_safety.mining.clustering import train as t
        t()
    if only in ("all", "association"):
        from chicago_safety.mining.association import train as t
        t()
    if only in ("all", "regression"):
        from chicago_safety.mining.regression import train as t
        t()


# ---- Step 6 ----------------------------------------------------------------
@main.command()
def visualize() -> None:
    """§6 — Render all 10 charts to data/outputs/figures/."""
    from chicago_safety.viz.render_all import render_all
    render_all()


# ---- Step 7 ----------------------------------------------------------------
@main.command()
def report() -> None:
    """§7 — Produce insights table + recommendations markdown."""
    from chicago_safety.reporting.insights import write_report as ins
    from chicago_safety.reporting.recommendations import write_report as rec
    ins()
    rec()


# ---- End-to-end ------------------------------------------------------------
@main.command("run-all")
@click.option("--skip-download", is_flag=True,
              help="Skip §2 (useful when raw files are already on disk).")
def run_all(skip_download: bool) -> None:
    """Run the full pipeline (§2 -> §7)."""
    from chicago_safety.orchestration import run_all as run_pipeline

    if skip_download:
        from chicago_safety.orchestration import raw_downloads_complete
        if not raw_downloads_complete():
            click.echo("Raw downloads are missing, so download step cannot be skipped.")
            raise click.Abort()

    run_pipeline()
    click.echo("Pipeline complete. Outputs in data/outputs/.")


# ---- Diagnostics -----------------------------------------------------------
@main.command()
def info() -> None:
    """Show resolved configuration."""
    click.echo(f"Project root : {settings.paths.root}")
    click.echo(f"DB URL       : {settings.db_url}")
    click.echo(f"DB dialect   : {settings.db_dialect}")
    click.echo(f"Scope years  : {settings.scope_year_min}..{settings.scope_year_max}")
    click.echo(f"Socrata token: {'set' if settings.socrata_app_token else 'not set'}")
    click.echo(f"Outputs      : {settings.paths.outputs}")


if __name__ == "__main__":
    main()
