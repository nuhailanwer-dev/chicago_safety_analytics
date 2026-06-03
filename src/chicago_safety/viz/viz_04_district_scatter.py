"""VIZ-04 — District Scatter: Total Crime Volume vs Arrest Rate %."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from chicago_safety.mining.data_access import DISTRICT_SCATTER_SQL, run_sql
from chicago_safety.viz.base import save_figure, setup_style


def render() -> Path:
    setup_style()
    df = run_sql(DISTRICT_SCATTER_SQL).dropna(subset=["district"])

    fig, ax = plt.subplots(figsize=(11, 8))
    # Bubble size scaled to total. Cap to keep tiny districts visible.
    sizes = (df["total"] / df["total"].max()) * 1500 + 60
    ax.scatter(df["total"], df["arrest_rate"], s=sizes, alpha=0.55,
               color="#1f77b4", edgecolor="white", linewidth=1.5)

    for _, row in df.iterrows():
        ax.annotate(str(row["district"]),
                    (row["total"], row["arrest_rate"]),
                    ha="center", va="center", fontsize=9, fontweight="bold")

    # Quadrant guides at median values
    ax.axvline(df["total"].median(), color="grey", linestyle="--", alpha=0.4)
    ax.axhline(df["arrest_rate"].median(), color="grey", linestyle="--", alpha=0.4)

    ax.set_title("District Profile: Crime Volume vs Arrest Rate")
    ax.set_xlabel("Total Crimes (2018-2024)")
    ax.set_ylabel("Arrest Rate (%)")
    return save_figure(fig, "VIZ_04_district_scatter")


if __name__ == "__main__":
    render()
