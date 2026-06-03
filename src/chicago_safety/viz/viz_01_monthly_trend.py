"""VIZ-01 — Monthly Crime Volume 2018-2024 with 12-month rolling avg + COVID band."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from chicago_safety.mining.data_access import MONTHLY_TREND_SQL, run_sql
from chicago_safety.viz.base import save_figure, setup_style


def render() -> Path:
    setup_style()
    df = run_sql(MONTHLY_TREND_SQL)
    df["period"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str) + "-01")
    df = df.sort_values("period")
    df["rolling_12"] = df["crime_count"].rolling(window=12, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["period"], df["crime_count"], label="Monthly Count", color="#1f77b4", linewidth=1.5)
    ax.plot(df["period"], df["rolling_12"], label="12-Month Rolling Avg",
            color="#ff7f0e", linewidth=2.5)

    # COVID-19 dip annotation (Apr–Jun 2020)
    ax.axvspan(pd.Timestamp("2020-04-01"), pd.Timestamp("2020-06-30"),
               color="grey", alpha=0.25, label="COVID-19 Dip")

    ax.set_title("Monthly Crime Volume — Chicago 2018-2024")
    ax.set_xlabel("Month-Year")
    ax.set_ylabel("Crime Count")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return save_figure(fig, "VIZ_01_crime_trends")


if __name__ == "__main__":
    render()
