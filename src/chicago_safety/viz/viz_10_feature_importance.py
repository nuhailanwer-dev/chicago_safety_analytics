"""VIZ-10 — Feature Importances from the Random Forest arrest predictor (§5.2)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from chicago_safety.config.settings import settings
from chicago_safety.viz.base import save_figure, setup_style


def render() -> Path:
    setup_style()
    metrics_path = settings.paths.models / "classification_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("classification_metrics.json not found — run mining first")
    data = json.loads(metrics_path.read_text())

    importances = data["feature_importances"]
    df = pd.DataFrame({"feature": list(importances.keys()),
                       "importance": list(importances.values())})
    df = df.sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(df["feature"], df["importance"], color="#1f77b4")
    for i, v in enumerate(df["importance"]):
        ax.text(v * 1.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_title("Random Forest Feature Importances — Arrest Prediction")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    return save_figure(fig, "VIZ_10_feature_importance")


if __name__ == "__main__":
    render()
