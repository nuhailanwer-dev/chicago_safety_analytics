"""VIZ-07 — Cluster profiles: normalised feature means per cluster (grouped bar)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chicago_safety.config.settings import settings
from chicago_safety.viz.base import CLUSTER_PALETTE, save_figure, setup_style


def render() -> Path:
    setup_style()
    metrics_path = settings.paths.models / "clustering_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("clustering_metrics.json not found — run mining first")
    data = json.loads(metrics_path.read_text())
    profiles = data["cluster_profiles"]
    df = pd.DataFrame(profiles).T   # clusters as rows, features as columns
    df.index = df.index.astype(int)
    df = df.sort_index()

    # Normalise each feature column to [0, 1] for visual comparability
    norm = (df - df.min()) / (df.max() - df.min()).replace(0, 1)

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(norm.columns))
    width = 0.8 / len(norm.index)
    for i, (cluster, row) in enumerate(norm.iterrows()):
        offset = (i - len(norm.index) / 2) * width + width / 2
        color = CLUSTER_PALETTE[int(cluster) % len(CLUSTER_PALETTE)]
        ax.bar(x + offset, row.values, width, label=f"Cluster {int(cluster)}", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(norm.columns, rotation=20, ha="right")
    ax.set_title("Cluster Profiles — Normalised Feature Means")
    ax.set_ylabel("Normalised Value (0-1)")
    ax.legend()
    return save_figure(fig, "VIZ_07_cluster_profiles")


if __name__ == "__main__":
    render()
