"""VIZ-09 — Actual vs Predicted monthly crime counts (3-district subplot)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.regression import forecast_next_months
from chicago_safety.viz.base import save_figure, setup_style

log = get_logger(__name__)


def _pick_three(districts: list[str]) -> list[str]:
    """Try the blueprint's preferred districts (1, 7, 11); fall back to first 3."""
    preferred = ["1", "7", "11"]
    chosen = [d for d in preferred if d in districts]
    if len(chosen) < 3:
        chosen += [d for d in districts if d not in chosen][: 3 - len(chosen)]
    return chosen[:3]


def render() -> Path:
    setup_style()
    pred_path = settings.paths.models / "regression_predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError("regression_predictions.parquet not found — run mining first")
    hist = pd.read_parquet(pred_path)
    hist["district"] = hist["district"].astype(str)
    hist["date"] = pd.to_datetime(hist["year"].astype(int).astype(str) + "-" +
                                  hist["month"].astype(int).astype(str) + "-01")

    try:
        future = forecast_next_months(months_ahead=6)
        future["district"] = future["district"].astype(str)
        future["date"] = pd.to_datetime(future["year"].astype(int).astype(str) + "-" +
                                        future["month"].astype(int).astype(str) + "-01")
    except Exception as exc:
        log.warning("Forecast generation failed (%s); rendering history only", exc)
        future = pd.DataFrame(columns=["district", "date", "predicted_gbr"])

    chosen = _pick_three(sorted(hist["district"].unique()))
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for ax, district in zip(axes, chosen):
        h = hist[hist["district"] == district].sort_values("date")
        ax.plot(h["date"], h["crime_count"], label="Actual", color="#1f77b4", linewidth=1.7)
        ax.plot(h["date"], h["predicted_gbr"], label="Predicted (GBR)",
                color="#d62728", linewidth=1.7, linestyle="--")
        f = future[future["district"] == district].sort_values("date")
        if not f.empty:
            ax.plot(f["date"], f["predicted_gbr"], label="6-Month Forecast",
                    color="#ff7f0e", linewidth=2.0)
            ax.fill_between(f["date"],
                            f["predicted_gbr"] * 0.85, f["predicted_gbr"] * 1.15,
                            color="#ff7f0e", alpha=0.15)
        ax.set_title(f"District {district}")
        ax.set_ylabel("Crime Count")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Month")
    fig.suptitle("Actual vs Predicted Monthly Crimes — GBR Forecast", y=1.00)
    return save_figure(fig, "VIZ_09_forecast_vs_actual")


if __name__ == "__main__":
    render()
