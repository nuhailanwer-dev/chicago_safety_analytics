"""VIZ-02 — Top 15 Crime Types by Volume (horizontal bar, severity-coloured)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from chicago_safety.mining.data_access import TOP_CRIME_TYPES_SQL, run_sql
from chicago_safety.viz.base import SEVERITY_GRADIENT, save_figure, setup_style


def render() -> Path:
    setup_style()
    df = run_sql(TOP_CRIME_TYPES_SQL).iloc[::-1]  # reverse for top-down display

    colors = [SEVERITY_GRADIENT[min(int(s) - 1, 4)] for s in df["severity_score"]]

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(df["primary_type"], df["cnt"], color=colors)
    # Count labels on bar ends
    for bar, n in zip(bars, df["cnt"]):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{int(n):,}", va="center", fontsize=9)

    ax.set_title("Top 15 Crime Types by Volume")
    ax.set_xlabel("Count")
    ax.set_ylabel("Primary Type")
    # Legend explaining the colour gradient
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SEVERITY_GRADIENT]
    ax.legend(handles, ["Severity 1 (minor)", "2", "3", "4", "5 (violent felony)"],
              loc="lower right", fontsize=9)
    return save_figure(fig, "VIZ_02_top_crime_types")


if __name__ == "__main__":
    render()
