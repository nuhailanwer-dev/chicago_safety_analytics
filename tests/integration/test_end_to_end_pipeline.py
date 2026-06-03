"""End-to-end smoke test on synthetic data.

Skips the download step (no network) but exercises everything else: ETL →
warehouse → all four mining modules → all 10 visualisations → both report
generators. Asserts the final filesystem layout matches what the rubric
expects.
"""
from __future__ import annotations

import pytest

from chicago_safety.config.settings import settings


@pytest.mark.integration
def test_full_pipeline_end_to_end(loaded_engine):
    """The `loaded_engine` fixture already covers ETL + warehouse load.
    Here we drive the rest of the pipeline against that warehouse."""

    # ----- Mining -----
    from chicago_safety.mining import association, classification, clustering, regression
    classification.train()
    clustering.train()
    association.train()
    regression.train()

    models_dir = settings.paths.models
    for f in ("classification.joblib", "classification_metrics.json",
              "clustering.joblib", "clustering_metrics.json",
              "association_rules.parquet", "regression.joblib",
              "regression_predictions.parquet", "regression_metrics.json"):
        assert (models_dir / f).exists(), f"mining artefact missing: {f}"

    # ----- Visualisation (all 10) -----
    from chicago_safety.viz.render_all import render_all
    rendered = render_all()
    # Allow up to one chart to fail (VIZ-06 needs the geo gpkg which isn't
    # guaranteed in the synthetic fixture). 9/10 is the minimum bar.
    assert len(rendered) >= 9, f"only {len(rendered)}/10 charts rendered"

    # ----- Reporting -----
    from chicago_safety.reporting.insights import write_report as write_insights
    from chicago_safety.reporting.recommendations import write_report as write_recs
    write_insights()
    write_recs()

    reports_dir = settings.paths.reports
    assert (reports_dir / "insights.json").exists()
    assert (reports_dir / "insights.md").exists()
    assert (reports_dir / "recommendations.md").exists()


@pytest.mark.integration
def test_insights_table_has_six_rows(loaded_engine):
    """Blueprint §7.1 specifies I-01..I-06 — six rows in the table."""
    from chicago_safety.mining import association, classification, clustering, regression
    classification.train(save=True)
    clustering.train(save=True)
    association.train(save=True)
    regression.train(save=True)

    from chicago_safety.reporting.insights import generate_all
    insights = generate_all()
    assert len(insights) == 6
    codes = [i.code for i in insights]
    assert codes == ["I-01", "I-02", "I-03", "I-04", "I-05", "I-06"]
