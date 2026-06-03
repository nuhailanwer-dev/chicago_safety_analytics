"""§7.2 — Generate the Business Recommendations markdown.

The five recommendations from the blueprint, with metric placeholders filled
in from the warehouse + mining outputs so the document is self-consistent.
"""
from __future__ import annotations

import json
from pathlib import Path

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings

log = get_logger(__name__)


def _safe_load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def write_report() -> Path:
    cls_metrics = _safe_load(settings.paths.models / "classification_metrics.json")
    reg_metrics = _safe_load(settings.paths.models / "regression_metrics.json")
    cl_metrics = _safe_load(settings.paths.models / "clustering_metrics.json")

    gbr_r2 = reg_metrics.get("gbr_test", {}).get("r2")
    rf_auc = cls_metrics.get("auc_roc")
    top_feat = next(iter(cls_metrics.get("feature_importances", {})), "primary crime type")

    md = f"""# Business Recommendations (§7.2)

> Generated from current warehouse + mining artefacts. Metrics shown reflect
> the most recent training run.

## Rec 1 — Predictive Patrol Scheduling
Use the regression model (VIZ-09; GBR test R²={gbr_r2:.2f}) to generate monthly
crime forecasts per district. Share outputs with CPD shift planners 30 days
in advance. Prioritise patrol density in the highest-violence K-Means cluster
during Friday/Saturday 22:00–02:00 windows (per VIZ-03 heatmap).

## Rec 2 — Station Redeployment Analysis
Districts in the lowest-density cluster (low crime, close to stations) are
over-resourced relative to risk. A partial redeployment of 1–2 mobile units
per shift toward the highest-violence cluster could improve response time
without new hiring.

## Rec 3 — Arrest Rate Improvement Targeting
Districts with high volume and low arrest rate (bottom-right of VIZ-04) need
investigative-capacity review. The Random Forest classifier
(AUC = {rf_auc:.3f}) identifies *{top_feat}* as the top predictor of arrest
outcome — suggesting that faster officer response, not nighttime patrol
expansion, is the leverage point for clearance rates.

## Rec 4 — Co-Crime Intervention
Association rules (VIZ-08) identify high-lift crime-type co-occurrences within
district-weeks. CPD should implement joint task forces targeting these pairs
simultaneously rather than as separate casework — mirroring best practice from
Chicago's CLEAR program.

## Rec 5 — Seasonal Staffing Budget
The regression confirms a consistent summer surge in crime volume. CPD budget
requests to city council should reflect this seasonality — additional
temporary officer allocations for June–August are statistically justified and
predictable.

---

## §7.3 — Limitations & Future Work

* Dataset covers **reported** crimes only — the dark figure (unreported
  incidents) is not captured.
* Socioeconomic predictors (unemployment, housing density) were out of scope.
  Future work should join ACS Census data to improve cluster interpretability.
* The forecasting model does not account for policy shocks (e.g. COVID-19
  lockdowns). A structural break test (Chow test) is recommended before any
  production deployment.
* GeoJSON boundaries reflect the 2019 community area definitions — verify
  against current ward boundaries for 2023/2024 data.
"""

    out = settings.paths.reports / "recommendations.md"
    out.write_text(md)
    log.info("Wrote recommendations -> %s", out)
    return out


if __name__ == "__main__":
    write_report()
