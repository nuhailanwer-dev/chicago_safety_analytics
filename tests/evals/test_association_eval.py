"""Eval gates for the §5.4 Apriori association-rule miner."""
from __future__ import annotations

import pytest

from chicago_safety.mining.association import (
    MIN_CONFIDENCE,
    MIN_LIFT,
    MIN_SUPPORT,
    train,
)


@pytest.fixture(scope="module")
def assoc_result(loaded_engine):
    return train(save=True)


@pytest.mark.eval
def test_transactions_produced(assoc_result):
    assert assoc_result.n_transactions > 0


@pytest.mark.eval
def test_at_least_one_frequent_itemset(assoc_result):
    # With our synthetic fixture (12 crime types, hotspot bias) min_support=0.05
    # comfortably produces frequent itemsets.
    assert assoc_result.n_frequent_itemsets > 0


@pytest.mark.eval
def test_rules_respect_thresholds(assoc_result):
    for r in assoc_result.top_rules:
        assert r["lift"] >= MIN_LIFT - 1e-6
        assert r["confidence"] >= MIN_CONFIDENCE - 1e-6
        assert r["support"] >= MIN_SUPPORT - 1e-6


@pytest.mark.eval
def test_top_rules_are_sorted_by_lift_descending(assoc_result):
    lifts = [r["lift"] for r in assoc_result.top_rules]
    assert lifts == sorted(lifts, reverse=True)


@pytest.mark.eval
def test_artefacts_persisted(tmp_outputs_dir):
    from chicago_safety.config.settings import settings
    assert (settings.paths.models / "association_rules.parquet").exists()
    assert (settings.paths.models / "association_frequent_itemsets.parquet").exists()
