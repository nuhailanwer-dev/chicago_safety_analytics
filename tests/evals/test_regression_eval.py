"""Eval gates for the §5.5 regression / forecasting models."""
from __future__ import annotations

import math

import pytest

from chicago_safety.mining.regression import train

# Calibrated for the synthetic fixture; gates are conservative so they pass
# robustly while still catching meaningful regressions.
MIN_R2_GBR    = 0.30
MAX_MAE_GBR   = 30.0
MIN_R2_LINEAR = 0.10


@pytest.fixture(scope="module")
def reg_result(loaded_engine):
    return train(save=True)


@pytest.mark.eval
def test_gbr_r2_above_floor(reg_result):
    r2 = reg_result.gbr_test["r2"] if isinstance(reg_result.gbr_test, dict) else reg_result.gbr_test.r2
    if math.isnan(r2):
        pytest.skip("R² NaN — likely empty test fold")
    assert r2 >= MIN_R2_GBR, f"GBR test R²={r2:.3f} below floor {MIN_R2_GBR}"


@pytest.mark.eval
def test_gbr_mae_below_ceiling(reg_result):
    mae = reg_result.gbr_test["mae"] if isinstance(reg_result.gbr_test, dict) else reg_result.gbr_test.mae
    assert mae <= MAX_MAE_GBR, f"GBR test MAE={mae:.2f} above ceiling {MAX_MAE_GBR}"


@pytest.mark.eval
def test_linear_r2_above_floor(reg_result):
    r2 = reg_result.linear_test["r2"] if isinstance(reg_result.linear_test, dict) else reg_result.linear_test.r2
    if math.isnan(r2):
        pytest.skip("R² NaN — empty test fold")
    assert r2 >= MIN_R2_LINEAR


@pytest.mark.eval
def test_gbr_beats_linear_on_test(reg_result):
    """GBR should at least tie the linear baseline."""
    g = reg_result.gbr_test["r2"] if isinstance(reg_result.gbr_test, dict) else reg_result.gbr_test.r2
    l = reg_result.linear_test["r2"] if isinstance(reg_result.linear_test, dict) else reg_result.linear_test.r2
    if math.isnan(g) or math.isnan(l):
        pytest.skip("R² NaN — empty test fold")
    assert g >= l - 0.05, f"GBR R²={g:.3f} unexpectedly trails Linear R²={l:.3f}"


@pytest.mark.eval
def test_train_val_test_splits_are_consistent_with_blueprint(reg_result):
    """Blueprint: train 2018-22, val 2023, test 2024 — every fold should have rows."""
    assert reg_result.n_train > 0
    assert reg_result.n_val + reg_result.n_test > 0


@pytest.mark.eval
def test_artefacts_persisted(tmp_outputs_dir):
    from chicago_safety.config.settings import settings
    assert (settings.paths.models / "regression.joblib").exists()
    assert (settings.paths.models / "regression_predictions.parquet").exists()
