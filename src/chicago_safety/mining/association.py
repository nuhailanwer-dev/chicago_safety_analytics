"""§5.4 — Association Rules: which crime types co-occur in district-weeks.

Basket = the set of distinct ``primary_type`` values seen in one (district, year, week)
group. We run Apriori with ``min_support=0.05`` and emit rules with
``min_confidence=0.60`` and ``min_lift=1.2``, sorted by lift descending.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.data_access import load_association_frame

log = get_logger(__name__)

MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.60
MIN_LIFT = 1.2


@dataclass
class AssociationResult:
    n_transactions: int
    n_frequent_itemsets: int
    n_rules: int
    top_rules: list[dict] = field(default_factory=list)   # top 20 by lift

    def to_dict(self) -> dict:
        return asdict(self)


def build_transactions(df: pd.DataFrame) -> list[list[str]]:
    """Aggregate fact rows into per-(district, year, week) baskets."""
    grouped = (
        df.dropna(subset=["district", "year", "week_of_year", "primary_type"])
        .groupby(["district", "year", "week_of_year"])["primary_type"]
        .agg(lambda s: sorted(set(s.astype(str))))
        .tolist()
    )
    return [list(items) for items in grouped]


def train(df: pd.DataFrame | None = None, save: bool = True) -> AssociationResult:
    df = df if df is not None else load_association_frame()
    transactions = build_transactions(df)
    log.info("Association: %d transactions (district-weeks)", len(transactions))

    if not transactions:
        raise ValueError("No transactions produced — check warehouse contents")

    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    df_te = pd.DataFrame(te_array, columns=te.columns_)

    freq = apriori(df_te, min_support=MIN_SUPPORT, use_colnames=True)
    log.info("  frequent itemsets: %d", len(freq))

    if freq.empty:
        rules = pd.DataFrame(columns=["antecedents", "consequents", "support",
                                      "confidence", "lift"])
    else:
        # mlxtend >=0.21 requires num_itemsets kwarg in some setups; signature varies.
        try:
            rules = association_rules(freq, metric="lift", min_threshold=MIN_LIFT)
        except TypeError:
            rules = association_rules(freq, metric="lift",
                                      min_threshold=MIN_LIFT, num_itemsets=len(freq))
        rules = rules[rules["confidence"] >= MIN_CONFIDENCE]
        rules = rules.sort_values("lift", ascending=False)

    log.info("  rules passing filters (conf>=%.2f, lift>=%.2f): %d",
             MIN_CONFIDENCE, MIN_LIFT, len(rules))

    top = rules.head(20).copy()
    top["antecedents"] = top["antecedents"].apply(lambda s: sorted(s))
    top["consequents"] = top["consequents"].apply(lambda s: sorted(s))

    result = AssociationResult(
        n_transactions=len(transactions),
        n_frequent_itemsets=len(freq),
        n_rules=len(rules),
        top_rules=top.to_dict(orient="records"),
    )

    if save:
        _persist(rules, freq, result)
    return result


def _persist(rules: pd.DataFrame, freq: pd.DataFrame, result: AssociationResult) -> None:
    models = settings.paths.models
    rules_out = rules.copy()
    if not rules_out.empty:
        rules_out["antecedents"] = rules_out["antecedents"].apply(lambda s: ",".join(sorted(s)))
        rules_out["consequents"] = rules_out["consequents"].apply(lambda s: ",".join(sorted(s)))
    rules_out.to_parquet(models / "association_rules.parquet", index=False)

    freq_out = freq.copy()
    if not freq_out.empty:
        freq_out["itemsets"] = freq_out["itemsets"].apply(lambda s: ",".join(sorted(s)))
    freq_out.to_parquet(models / "association_frequent_itemsets.parquet", index=False)

    (models / "association_metrics.json").write_text(json.dumps(result.to_dict(), indent=2, default=str))
    log.info("Saved association artefacts -> %s", models)


if __name__ == "__main__":
    train()
