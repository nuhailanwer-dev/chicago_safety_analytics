"""VIZ-05 — Arrest vs No-Arrest proportion (donut)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from chicago_safety.mining.data_access import ARREST_PROPORTION_SQL, run_sql
from chicago_safety.viz.base import save_figure, setup_style


def render() -> Path:
    setup_style()
    df = run_sql(ARREST_PROPORTION_SQL)
    df["label"] = df["arrest_made"].map({True: "Arrest", False: "No Arrest",
                                         1: "Arrest", 0: "No Arrest"})
    df = df.dropna(subset=["label"]).groupby("label", as_index=False)["cnt"].sum()

    colors = {"Arrest": "#2ca02c", "No Arrest": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, _, autotexts = ax.pie(
        df["cnt"], labels=df["label"], colors=[colors[l] for l in df["label"]],
        autopct="%1.1f%%", startangle=90, pctdistance=0.78,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontweight("bold")
    ax.set_title("Arrest vs No-Arrest — 2018-2024")
    return save_figure(fig, "VIZ_05_arrest_pie")


if __name__ == "__main__":
    render()
