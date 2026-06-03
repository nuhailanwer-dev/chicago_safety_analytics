"""§5.2 — Classification: Random Forest arrest prediction.

Implements the blueprint pipeline verbatim:
    Query  -> Encode categoricals -> Scale numerics
    -> 80/20 stratified split
    -> RandomForestClassifier(n_estimators=200, max_depth=12,
                              class_weight='balanced', random_state=42)
    -> Report accuracy, precision, recall, F1, AUC-ROC, confusion matrix
    -> Extract feature_importances_

Result is persisted to ``data/outputs/models/classification.joblib`` along with
a JSON metrics file. Both are loaded by viz modules (VIZ-10 feature importance,
VIZ-05 arrest pie) and by eval tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.data_access import load_classification_frame

log = get_logger(__name__)

CATEGORICAL = ["season", "district", "community_area"]
NUMERIC = ["severity_score", "is_violent", "hour_of_day", "is_weekend",
           "distance_to_station", "domestic", "crime_type_key"]
TARGET = "arrest_made"


@dataclass
class ClassificationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    confusion_matrix: list[list[int]]
    feature_importances: dict[str, float]
    n_train: int
    n_test: int

    def to_dict(self) -> dict:
        return asdict(self)


def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, LabelEncoder], StandardScaler]:
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    # NB: blueprint specifies LabelEncoder; we use it per categorical column
    # (not OrdinalEncoder/OneHot) to match the spec exactly.
    encoders: dict[str, LabelEncoder] = {}
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna("MISSING")
            enc = LabelEncoder()
            df[c] = enc.fit_transform(df[c])
            encoders[c] = enc

    # is_violent comes from PG as bool; cast for the scaler.
    if "is_violent" in df.columns:
        df["is_violent"] = df["is_violent"].astype(int)
    if "domestic" in df.columns:
        df["domestic"] = df["domestic"].astype(int)
    if "is_weekend" in df.columns:
        df["is_weekend"] = df["is_weekend"].astype(int)
    if "distance_to_station" in df.columns:
        df["distance_to_station"] = pd.to_numeric(df["distance_to_station"], errors="coerce").fillna(0.0)

    feature_cols = [c for c in (CATEGORICAL + NUMERIC) if c in df.columns]
    X = df[feature_cols]
    y = df[TARGET]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=X.index)
    return X_scaled, y, encoders, scaler


def train(df: pd.DataFrame | None = None, save: bool = True) -> ClassificationResult:
    df = df if df is not None else load_classification_frame()
    log.info("Classification: %d rows, target balance arrest=%d / no_arrest=%d",
             len(df), int(df[TARGET].sum()), int((df[TARGET] == 0).sum()))

    X, y, encoders, scaler = _prepare(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=settings.random_state
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=settings.random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    # AUC needs probabilities — guard against the degenerate single-class case.
    if len(np.unique(y_test)) < 2:
        auc = float("nan")
        log.warning("AUC undefined (only one class in y_test)")
    else:
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, y_proba))

    cm = confusion_matrix(y_test, y_pred).tolist()
    importances = dict(zip(X.columns, model.feature_importances_))
    importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

    result = ClassificationResult(
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        f1=float(f1_score(y_test, y_pred, zero_division=0)),
        auc_roc=auc,
        confusion_matrix=cm,
        feature_importances={k: float(v) for k, v in importances.items()},
        n_train=len(X_train),
        n_test=len(X_test),
    )

    log.info("Classification report:\n%s", classification_report(y_test, y_pred, zero_division=0))
    log.info("Result: %s", result)

    if save:
        _persist(model, scaler, encoders, result)
    return result


def _persist(model, scaler, encoders, result: ClassificationResult) -> None:
    models_dir = settings.paths.models
    joblib.dump({"model": model, "scaler": scaler, "encoders": encoders},
                models_dir / "classification.joblib")
    (models_dir / "classification_metrics.json").write_text(json.dumps(result.to_dict(), indent=2))
    log.info("Saved classification artefacts -> %s", models_dir)


if __name__ == "__main__":
    train()
