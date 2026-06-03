"""Shared visualisation helpers.

Every chart module imports :func:`setup_style` and :func:`save_figure` from
here so styling stays consistent across the report.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)

# Use a non-interactive backend for headless / CI / pytest runs.
matplotlib.use("Agg")

# 5-colour palette for K-Means clusters (blueprint VIZ-06)
CLUSTER_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# Severity gradient green->red for VIZ-02
SEVERITY_GRADIENT = ["#2ca02c", "#9acd32", "#ffcc00", "#ff7f0e", "#d62728"]

DPI = 300


def setup_style() -> None:
    """Apply consistent style to all charts."""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "figure.dpi": 100,           # display dpi (save dpi is overridden)
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 16,
    })


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Persist a figure to ``data/outputs/figures/<name>.png`` at 300dpi."""
    out_dir = settings.paths.figures
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out)
    return out
