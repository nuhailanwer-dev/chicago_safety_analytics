"""§5.3 — Clustering: K-Means crime hotspot zones.

Per-community-area features, scaled, k=5 (with elbow method also computed
across k=2..10 for the report).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.data_access import load_clustering_frame

log = get_logger(__name__)

FEATURES = ["total_crimes", "pct_violent", "pct_domestic",
            "pct_night_crimes", "avg_distance_to_station", "arrest_rate"]
K_DEFAULT = 5


@dataclass
class ClusteringResult:
    k: int
    silhouette: float
    inertia: float
    elbow: list[dict] = field(default_factory=list)         # [{k, inertia, silhouette}, ...]
    cluster_profiles: dict[str, dict[str, float]] = field(default_factory=dict)
    assignments: dict[str, int] = field(default_factory=dict)  # community_area -> cluster

    def to_dict(self) -> dict:
        return asdict(self)


def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    df = df.dropna(subset=["community_area"]).copy()
    df["community_area"] = df["community_area"].astype(str)
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES].to_numpy())
    return df, X, scaler


def elbow(X: np.ndarray, k_min: int = 2, k_max: int = 10) -> list[dict]:
    """Compute inertia & silhouette across a k range. Used in the report."""
    out: list[dict] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=settings.random_state, n_init=10)
        labels = km.fit_predict(X)
        sil = float(silhouette_score(X, labels)) if k > 1 and len(set(labels)) > 1 else float("nan")
        out.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
    return out


def train(df: pd.DataFrame | None = None, k: int = K_DEFAULT, save: bool = True) -> ClusteringResult:
    df = df if df is not None else load_clustering_frame()
    log.info("Clustering: %d areas, %d features, k=%d", len(df), len(FEATURES), k)

    df_clean, X, scaler = _prepare(df)
    if len(df_clean) <= k:
        raise ValueError(f"Need more samples than clusters (got {len(df_clean)} samples, k={k})")

    elbow_data = elbow(X)

    km = KMeans(n_clusters=k, random_state=settings.random_state, n_init=10)
    labels = km.fit_predict(X)
    sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else float("nan")

    df_clean["cluster"] = labels
    profiles = (
        df_clean.groupby("cluster")[FEATURES]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )
    assignments = dict(zip(df_clean["community_area"].astype(str), df_clean["cluster"].astype(int)))

    result = ClusteringResult(
        k=k,
        silhouette=sil,
        inertia=float(km.inertia_),
        elbow=elbow_data,
        cluster_profiles={str(c): {kk: float(vv) for kk, vv in p.items()} for c, p in profiles.items()},
        assignments=assignments,
    )
    log.info("k=%d silhouette=%.3f inertia=%.1f", k, sil, km.inertia_)

    if save:
        _persist(km, scaler, result, df_clean)
    return result


def _persist(model, scaler, result: ClusteringResult, df_with_labels: pd.DataFrame) -> None:
    models = settings.paths.models
    joblib.dump({"model": model, "scaler": scaler, "feature_order": FEATURES},
                models / "clustering.joblib")
    (models / "clustering_metrics.json").write_text(json.dumps(result.to_dict(), indent=2))
    df_with_labels.to_parquet(models / "clustering_assignments.parquet", index=False)
    log.info("Saved clustering artefacts -> %s", models)


if __name__ == "__main__":
    train()
