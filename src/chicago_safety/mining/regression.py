"""§5.5 — Regression: monthly crime volume forecast per district.

Features: month, quarter, year, is_summer, is_holiday_month, lag_1, lag_3,
lag_12 (rolling lags), one-hot district.

Time-split: train 2018–2022 / validate 2023 / test 2024.
Models: LinearRegression baseline + GradientBoostingRegressor advanced.
Metrics: MAE, RMSE, R² for both.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from chicago_safety.config.logging_config import get_logger
from chicago_safety.config.settings import settings
from chicago_safety.mining.data_access import load_regression_frame

log = get_logger(__name__)


@dataclass
class ModelMetrics:
    mae: float
    rmse: float
    r2: float


@dataclass
class RegressionResult:
    linear_val: ModelMetrics
    linear_test: ModelMetrics
    gbr_val: ModelMetrics
    gbr_test: ModelMetrics
    n_train: int
    n_val: int
    n_test: int

    def to_dict(self) -> dict:
        return asdict(self)


def _feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Lags + date flags."""
    df = df.copy()
    df["district"] = df["district"].astype(str)
    df = df.sort_values(["district", "year", "month"])
    df["is_summer"] = df["month"].isin([6, 7, 8]).astype(int)
    df["is_holiday_month"] = df["month"].isin([11, 12]).astype(int)
    for lag in (1, 3, 12):
        df[f"lag_{lag}_month_count"] = df.groupby("district")["crime_count"].shift(lag)
    return df


def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    drop = {"crime_count"}
    feat_df = df.drop(columns=[c for c in drop if c in df.columns]).copy()
    feat_df = pd.get_dummies(feat_df, columns=["district"], drop_first=False)
    return feat_df, df["crime_count"]


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> ModelMetrics:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return ModelMetrics(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=rmse,
        r2=float(r2_score(y_true, y_pred)),
    )


def train(df: pd.DataFrame | None = None, save: bool = True) -> RegressionResult:
    df = df if df is not None else load_regression_frame()
    df = _feature_engineer(df).dropna()

    train_df = df[df["year"].between(2018, 2022)]
    val_df   = df[df["year"] == 2023]
    test_df  = df[df["year"] == 2024]
    log.info("Regression splits: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    # Build the union of dummies so every split shares columns
    X_all, y_all = _split_xy(df)
    train_idx = df["year"].between(2018, 2022)
    val_idx   = df["year"] == 2023
    test_idx  = df["year"] == 2024

    X_train, y_train = X_all.loc[train_idx], y_all.loc[train_idx]
    X_val,   y_val   = X_all.loc[val_idx],   y_all.loc[val_idx]
    X_test,  y_test  = X_all.loc[test_idx],  y_all.loc[test_idx]

    if X_train.empty:
        raise ValueError("No training data — check year range or data availability")

    # Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_val   = _metrics(y_val,  lr.predict(X_val))  if len(X_val)  else ModelMetrics(float("nan"),) * 3
    lr_test  = _metrics(y_test, lr.predict(X_test)) if len(X_test) else ModelMetrics(float("nan"),) * 3

    # Advanced: Gradient Boosting Regressor
    gbr = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, random_state=settings.random_state,
    )
    gbr.fit(X_train, y_train)
    gbr_val  = _metrics(y_val,  gbr.predict(X_val))  if len(X_val)  else ModelMetrics(float("nan"),) * 3
    gbr_test = _metrics(y_test, gbr.predict(X_test)) if len(X_test) else ModelMetrics(float("nan"),) * 3

    log.info("Linear  val: %s", lr_val)
    log.info("Linear test: %s", lr_test)
    log.info("GBR     val: %s", gbr_val)
    log.info("GBR    test: %s", gbr_test)

    result = RegressionResult(
        linear_val=lr_val, linear_test=lr_test,
        gbr_val=gbr_val, gbr_test=gbr_test,
        n_train=len(X_train), n_val=len(X_val), n_test=len(X_test),
    )

    if save:
        _persist(lr, gbr, df, X_all, result)
    return result


def _persist(lr, gbr, df: pd.DataFrame, X_all: pd.DataFrame, result: RegressionResult) -> None:
    models = settings.paths.models
    joblib.dump({"linear": lr, "gbr": gbr, "feature_columns": list(X_all.columns)},
                models / "regression.joblib")
    (models / "regression_metrics.json").write_text(json.dumps(result.to_dict(), indent=2))

    # Predictions for VIZ-09
    df_out = df.copy()
    df_out["predicted_linear"] = lr.predict(X_all)
    df_out["predicted_gbr"]    = gbr.predict(X_all)
    df_out.to_parquet(models / "regression_predictions.parquet", index=False)
    log.info("Saved regression artefacts -> %s", models)


def forecast_next_months(months_ahead: int = 6) -> pd.DataFrame:
    """Naive recursive forecast — generate `months_ahead` future predictions
    per district using the persisted GBR model.

    Blueprint asks for "6-month forward predictions for each district".
    """
    models = settings.paths.models
    bundle = joblib.load(models / "regression.joblib")
    gbr = bundle["gbr"]
    feature_cols: list[str] = bundle["feature_columns"]

    hist = pd.read_parquet(models / "regression_predictions.parquet")
    out = []
    for district, dgroup in hist.groupby("district"):
        dgroup = dgroup.sort_values(["year", "month"]).copy()
        # Roll forward month-by-month, refreshing lags
        for _ in range(months_ahead):
            last = dgroup.iloc[-1].copy()
            new_year = int(last["year"])
            new_month = int(last["month"]) + 1
            if new_month > 12:
                new_month = 1
                new_year += 1
            new_quarter = (new_month - 1) // 3 + 1
            new_row = {
                "district": district,
                "year": new_year, "month": new_month, "quarter": new_quarter,
                "is_summer": 1 if new_month in (6, 7, 8) else 0,
                "is_holiday_month": 1 if new_month in (11, 12) else 0,
                "lag_1_month_count":  dgroup["crime_count"].iloc[-1],
                "lag_3_month_count":  dgroup["crime_count"].iloc[-3] if len(dgroup) >= 3 else dgroup["crime_count"].iloc[-1],
                "lag_12_month_count": dgroup["crime_count"].iloc[-12] if len(dgroup) >= 12 else dgroup["crime_count"].iloc[-1],
                "crime_count": np.nan,
            }
            future_df = pd.DataFrame([new_row])
            future_df = pd.get_dummies(future_df, columns=["district"], drop_first=False)
            for col in feature_cols:
                if col not in future_df.columns:
                    future_df[col] = 0
            future_df = future_df[feature_cols]
            pred = float(gbr.predict(future_df)[0])
            new_row["predicted_gbr"] = pred
            new_row["crime_count"] = pred       # feed forward
            dgroup = pd.concat([dgroup, pd.DataFrame([new_row])], ignore_index=True)
            out.append(new_row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    train()
