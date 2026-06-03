"""VIZ-03 — Crime Frequency Heatmap: Hour-of-Day × Day-of-Week."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from chicago_safety.mining.data_access import HOUR_DAY_HEATMAP_SQL, run_sql
from chicago_safety.viz.base import save_figure, setup_style

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def render() -> Path:
    setup_style()
    df = run_sql(HOUR_DAY_HEATMAP_SQL)
    pivot = (
        df.pivot_table(index="day_name", columns="hour_of_day",
                       values="cnt", aggfunc="sum", fill_value=0)
        .reindex(DAY_ORDER)
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(pivot, cmap="YlOrRd", annot=False, fmt="d", ax=ax,
                cbar_kws={"label": "Crime Count"})
    ax.set_title("Crime Frequency: Hour of Day × Day of Week")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Day of Week")
    return save_figure(fig, "VIZ_03_heatmap")


if __name__ == "__main__":
    render()
