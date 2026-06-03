"""VIZ-08 — Association Rules: Antecedent × Consequent lift matrix."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.viz.base import save_figure, setup_style

log = get_logger(__name__)


def render() -> Path:
    setup_style()
    rules_path = settings.paths.models / "association_rules.parquet"
    if not rules_path.exists():
        raise FileNotFoundError("association_rules.parquet not found — run mining first")
    rules = pd.read_parquet(rules_path)

    if rules.empty:
        # Render empty placeholder rather than crash — useful in CI on tiny data
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, "No rules met thresholds\n(min_support=0.05, min_lift=1.2)",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_title("Association Rules — Lift Matrix")
        ax.axis("off")
        return save_figure(fig, "VIZ_08_assoc_lift_matrix")

    rules = rules[rules["lift"] > 1.2].copy()
    pivot = rules.pivot_table(index="antecedents", columns="consequents",
                              values="lift", aggfunc="max")

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues",
                cbar_kws={"label": "Lift"}, ax=ax, linewidths=0.5)
    ax.set_title("Association Rules — Lift Matrix (lift > 1.2)")
    ax.set_xlabel("Consequent")
    ax.set_ylabel("Antecedent")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return save_figure(fig, "VIZ_08_assoc_lift_matrix")


if __name__ == "__main__":
    render()
