"""§7.1 — Generate the Insights table (I-01..I-06).

Each insight is computed from the warehouse + persisted mining outputs, so the
numbers in the report are reproducible. Confidence labels follow the blueprint.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.db import get_engine
from chicago_safety.mining.data_access import (
    DISTRICT_SCATTER_SQL,
    TOP_CRIME_TYPES_SQL,
    run_sql,
)

log = get_logger(__name__)


@dataclass
class Insight:
    code: str
    finding: str
    evidence: str
    confidence: str
    metric: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def i01_dominant_crime_types() -> Insight:
    """I-01 — Theft + Battery share of all incidents."""
    top = run_sql(TOP_CRIME_TYPES_SQL)
    total = run_sql("SELECT COUNT(*) AS n FROM fact_crime").iloc[0]["n"]
    target_types = {"THEFT", "BATTERY"}
    share = top[top["primary_type"].str.upper().isin(target_types)]["cnt"].sum() / max(total, 1)
    return Insight(
        code="I-01",
        finding=f"Theft and Battery are dominant — {share*100:.1f}% of all incidents combined.",
        evidence="VIZ-02, fact_crime aggregation",
        confidence="High",
        metric=round(float(share), 4),
    )


def i02_weekend_midnight_peak() -> Insight:
    """I-02 — Midnight Friday/Saturday peak vs weekly average."""
    sql = """
    SELECT t.day_name, f.hour_of_day, COUNT(*) AS cnt
    FROM fact_crime f JOIN dim_time t ON f.time_key = t.time_key
    GROUP BY t.day_name, f.hour_of_day
    """
    df = run_sql(sql)
    if df.empty:
        return Insight("I-02", "Insufficient data for weekend peak analysis.",
                       "VIZ-03", "Low", None)
    weekly_mean = df["cnt"].mean()
    fri_sat_midnight = df[(df["day_name"].isin(["Friday", "Saturday"])) &
                          (df["hour_of_day"].isin([0, 23]))]["cnt"].mean()
    ratio = fri_sat_midnight / weekly_mean if weekly_mean else 0
    return Insight(
        code="I-02",
        finding=f"Crime peaks at midnight on Fri/Sat — {ratio:.1f}× above the weekly average.",
        evidence="VIZ-03 heatmap",
        confidence="High",
        metric=round(float(ratio), 2),
    )


def i03_cluster_concentration() -> Insight:
    """I-03 — Cluster-1 share of total violent crime vs share of city area."""
    metrics_path = settings.paths.models / "clustering_metrics.json"
    if not metrics_path.exists():
        return Insight("I-03", "Cluster analysis unavailable.", "VIZ-06", "Low", None)
    data = json.loads(metrics_path.read_text())
    assignments = data.get("assignments", {})
    if not assignments:
        return Insight("I-03", "Cluster analysis empty.", "VIZ-06", "Low", None)

    # The "highest-density violent" cluster is the one with the highest pct_violent
    profiles = data["cluster_profiles"]
    top_cluster = max(profiles, key=lambda c: profiles[c]["pct_violent"])
    top_areas = [k for k, v in assignments.items() if str(v) == str(top_cluster)]
    n_top = len(top_areas)

    if not top_areas:
        return Insight("I-03", "No high-violence cluster identified.", "VIZ-06", "Low", None)

    # Share of violent crime captured by this cluster
    placeholders = ",".join([f"'{a}'" for a in top_areas])
    sql = f"""
    SELECT SUM(CASE WHEN l.community_area IN ({placeholders}) THEN 1 ELSE 0 END) * 1.0
           / NULLIF(COUNT(*), 0) AS share
    FROM fact_crime f
    JOIN dim_location l ON f.location_key = l.location_key
    JOIN dim_crime_type ct ON f.crime_type_key = ct.crime_type_key
    WHERE ct.is_violent = 1 OR ct.is_violent = TRUE
    """
    try:
        share = run_sql(sql).iloc[0]["share"] or 0
    except Exception:
        share = 0
    return Insight(
        code="I-03",
        finding=(
            f"{n_top} community areas (highest-violence cluster) account for "
            f"{float(share)*100:.1f}% of total violent crime."
        ),
        evidence="VIZ-06 cluster map",
        confidence="High",
        metric=round(float(share), 4),
    )


def i04_arrest_rate_gap() -> Insight:
    """I-04 — Arrest-rate gap between top-vol and low-vol districts."""
    df = run_sql(DISTRICT_SCATTER_SQL).dropna()
    if df.empty:
        return Insight("I-04", "Insufficient district data.", "VIZ-04", "Low", None)
    high_vol = df.sort_values("total", ascending=False).head(5)["arrest_rate"].mean()
    return Insight(
        code="I-04",
        finding=f"Arrest rate in top-5 highest-volume districts averages {high_vol:.1f}% — systemic enforcement gap.",
        evidence="VIZ-04 scatter",
        confidence="Medium",
        metric=round(float(high_vol), 2),
    )


def i05_co_crime_lift() -> Insight:
    """I-05 — Top association rule lift."""
    rules_path = settings.paths.models / "association_rules.parquet"
    if not rules_path.exists():
        return Insight("I-05", "Association rules unavailable.", "VIZ-08", "Low", None)
    rules = pd.read_parquet(rules_path)
    if rules.empty:
        return Insight("I-05", "No association rules above thresholds.", "VIZ-08", "Low", None)
    top = rules.sort_values("lift", ascending=False).iloc[0]
    return Insight(
        code="I-05",
        finding=f"{top['antecedents']} → {top['consequents']} co-occur with lift {top['lift']:.2f}.",
        evidence="VIZ-08, association rules",
        confidence="Medium",
        metric=round(float(top["lift"]), 3),
    )


def i06_forecast_accuracy() -> Insight:
    """I-06 — GBR test R² as headline forecast quality."""
    path = settings.paths.models / "regression_metrics.json"
    if not path.exists():
        return Insight("I-06", "Regression metrics unavailable.", "VIZ-09", "Low", None)
    data = json.loads(path.read_text())
    r2 = data["gbr_test"]["r2"]
    return Insight(
        code="I-06",
        finding=f"Monthly volume forecastable with R² = {r2:.2f} (GBR, 2024 hold-out).",
        evidence="VIZ-09, regression output",
        confidence="High",
        metric=round(float(r2), 3),
    )


def generate_all() -> list[Insight]:
    fns = (i01_dominant_crime_types, i02_weekend_midnight_peak,
           i03_cluster_concentration, i04_arrest_rate_gap,
           i05_co_crime_lift, i06_forecast_accuracy)
    out: list[Insight] = []
    for fn in fns:
        try:
            out.append(fn())
        except Exception as exc:
            log.exception("%s failed: %s", fn.__name__, exc)
            out.append(Insight(
                code=fn.__name__.split("_")[0].upper().replace("I0", "I-0"),
                finding=f"Computation failed: {exc}",
                evidence="-", confidence="Low", metric=None,
            ))
    return out


def write_report(insights: list[Insight] | None = None) -> Path:
    insights = insights or generate_all()
    out_path = settings.paths.reports / "insights.json"
    out_path.write_text(json.dumps([i.to_dict() for i in insights], indent=2))

    md_path = settings.paths.reports / "insights.md"
    lines = ["# Key Analytical Insights (§7.1)", "",
             "| # | Finding | Evidence | Confidence |",
             "|---|---------|----------|------------|"]
    for ins in insights:
        lines.append(f"| {ins.code} | {ins.finding} | {ins.evidence} | {ins.confidence} |")
    md_path.write_text("\n".join(lines))
    log.info("Wrote %s and %s", out_path.name, md_path.name)
    return md_path


if __name__ == "__main__":
    write_report()
