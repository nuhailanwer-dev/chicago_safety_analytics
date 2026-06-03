"""Eval gates for the §5.2 Random Forest classifier.

These run against the synthetic warehouse, which has embedded signal (violent
crimes get higher arrest rates, hotspot districts get lower) so a properly
configured model should easily pass the gates. If a future change drops
performance below the floor, the build fails — exactly what eval gates exist
for.

Gates calibrated against the synthetic fixture, NOT against real Chicago data.
For real-data gates, tighten the thresholds.
"""
from __future__ import annotations

import pytest

from chicago_safety.mining.classification import train

# Calibrated for the n=5000 synthetic fixture.
# Lower bounds chosen to be a comfortable distance from "lucky baseline".
MIN_ACCURACY = 0.60
MIN_AUC      = 0.65
MIN_F1       = 0.30   # arrest is rare-ish; F1 is the conservative metric
MIN_PRECISION = 0.30
MIN_RECALL    = 0.30


@pytest.fixture(scope="module")
def cls_result(loaded_engine):
    """Train once per module, reuse across the gate assertions."""
    return train(save=True)


@pytest.mark.eval
def test_classification_accuracy_above_floor(cls_result):
    assert cls_result.accuracy >= MIN_ACCURACY, (
        f"Classifier accuracy {cls_result.accuracy:.3f} fell below floor "
        f"{MIN_ACCURACY}. Investigate feature/data regressions."
    )


@pytest.mark.eval
def test_classification_auc_above_floor(cls_result):
    # AUC may be NaN if test split has a single class (won't happen with our fixture)
    assert cls_result.auc_roc == cls_result.auc_roc, "AUC was NaN"
    assert cls_result.auc_roc >= MIN_AUC, (
        f"AUC {cls_result.auc_roc:.3f} below floor {MIN_AUC}"
    )


@pytest.mark.eval
def test_classification_f1_above_floor(cls_result):
    assert cls_result.f1 >= MIN_F1, f"F1 {cls_result.f1:.3f} below floor {MIN_F1}"


@pytest.mark.eval
def test_classification_precision_and_recall_above_floor(cls_result):
    assert cls_result.precision >= MIN_PRECISION
    assert cls_result.recall    >= MIN_RECALL


@pytest.mark.eval
def test_feature_importances_present_and_sum_to_one(cls_result):
    importances = cls_result.feature_importances
    assert importances, "no feature importances returned"
    total = sum(importances.values())
    assert abs(total - 1.0) < 0.01, f"importance sum was {total}"


@pytest.mark.eval
def test_artefacts_are_persisted(tmp_outputs_dir):
    from chicago_safety.config.settings import settings
    assert (settings.paths.models / "classification.joblib").exists()
    assert (settings.paths.models / "classification_metrics.json").exists()
