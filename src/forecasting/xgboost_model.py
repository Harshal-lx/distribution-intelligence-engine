"""Modular XGBoost point forecaster.

The model consumes the leakage-free feature table produced by
``src.data_pipeline.preprocessor``, splits it strictly chronologically, trains a
single global ``XGBRegressor`` over all store/SKU series, and then forecasts the
configured horizon recursively day by day. Recursive forecasts feed each day's
prediction back into the lag and rolling features of the following day, clipped
at zero units.

Run directly with::

    python -m src.forecasting.xgboost_model
    # or
    python src/forecasting/xgboost_model.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from xgboost import XGBRegressor

from src.forecasting.base import (
    FORECAST_COLUMNS,
    BaseForecaster,
    mape,
    rmse,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

GROUP_KEYS = ["store_id", "sku_id"]
TARGET_COLUMN = "units_sold"
ID_COLUMNS = ["date", "store_id", "sku_id"]

FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
    "unit_price",
    "promo_flag",
    "store_code",
    "sku_code",
]
ROLLING_WINDOW = 7
MIN_HISTORY_DAYS = 14

# Fallbacks only; the authoritative hyperparameters live in ``config.yaml``
# under ``forecasting.xgboost``.
DEFAULT_XGBOOST_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": 42,
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the project YAML configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else base / path


def _require_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


class XGBoostPointForecaster(BaseForecaster):
    """Global gradient-boosted point forecaster with recursive lag updates."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        forecasting_config = self.config["forecasting"]

        self.horizon_days = int(forecasting_config["horizon_days"])
        self.test_days = int(forecasting_config["test_days"])
        self.params = {
            **DEFAULT_XGBOOST_PARAMS,
            **forecasting_config.get("xgboost", {}),
            **(params or {}),
        }

        self.model: XGBRegressor | None = None
        self.store_categories: list[str] = []
        self.sku_categories: list[str] = []
        self.feature_columns = list(FEATURE_COLUMNS)
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def _encode_ids(self, frame: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Attach stable integer codes for ``store_id`` and ``sku_id``.

        Categories are learned once during ``fit`` and stored on the model, so
        training and inference always agree on the encoding. Unseen identifiers
        receive ``-1``.
        """
        encoded = frame.copy()
        if fit:
            self.store_categories = sorted(
                encoded["store_id"].astype(str).unique().tolist()
            )
            self.sku_categories = sorted(
                encoded["sku_id"].astype(str).unique().tolist()
            )

        encoded["store_code"] = pd.Categorical(
            encoded["store_id"].astype(str), categories=self.store_categories
        ).codes
        encoded["sku_code"] = pd.Categorical(
            encoded["sku_id"].astype(str), categories=self.sku_categories
        ).codes
        return encoded

    def _design_matrix(self, frame: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Select and validate the model feature matrix."""
        encoded = self._encode_ids(frame, fit=fit)
        missing = [
            column for column in self.feature_columns if column not in encoded.columns
        ]
        if missing:
            raise ValueError(f"feature frame is missing columns: {missing}")

        matrix = encoded[self.feature_columns].astype("float64")
        if matrix.isna().any().any():
            null_columns = matrix.columns[matrix.isna().any()].tolist()
            raise ValueError(
                f"feature frame contains null values in columns: {null_columns}"
            )
        return matrix

    # ------------------------------------------------------------------
    # Chronological split
    # ------------------------------------------------------------------
    def chronological_split(
        self,
        features_df: pd.DataFrame,
        test_days: int | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split features into past-train and latest-``test_days``-test frames.

        The split is strictly by calendar date: every training row is older
        than every test row. No shuffling and no random sampling.
        """
        _require_columns(features_df, [*ID_COLUMNS, TARGET_COLUMN], "features")

        window = int(test_days if test_days is not None else self.test_days)
        if window <= 0:
            raise ValueError("test_days must be a positive integer")

        frame = features_df.copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()

        last_date = frame["date"].max()
        test_start = last_date - pd.Timedelta(days=window - 1)
        train = frame.loc[frame["date"] < test_start].reset_index(drop=True)
        test = frame.loc[frame["date"] >= test_start].reset_index(drop=True)

        if train.empty or test.empty:
            raise ValueError(
                "not enough history for the requested chronological split: "
                f"train={len(train)} rows, test={len(test)} rows"
            )
        return train, test

    # ------------------------------------------------------------------
    # Training and scoring
    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "XGBoostPointForecaster":
        """Fit the global regressor on a chronological training frame."""
        _require_columns(train_df, [*ID_COLUMNS, TARGET_COLUMN], "train_df")
        matrix = self._design_matrix(train_df, fit=True)
        target = train_df[TARGET_COLUMN].astype("float64")

        self.model = XGBRegressor(**self.params)
        self.model.fit(matrix, target)
        self.is_fitted = True
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict demand for rows of an already-engineered feature frame."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("forecaster is not fitted; call fit() first")
        predictions = self.model.predict(self._design_matrix(frame))
        return np.clip(np.asarray(predictions, dtype="float64"), 0.0, None)

    def evaluate(self, test_df: pd.DataFrame) -> dict[str, float]:
        """Score the fitted model on a strictly later hold-out window."""
        _require_columns(test_df, [*ID_COLUMNS, TARGET_COLUMN], "test_df")
        actual = test_df[TARGET_COLUMN].to_numpy(dtype="float64")
        predicted = self.predict(test_df)

        metrics = {
            "rmse": rmse(actual, predicted),
            "mape": mape(actual, predicted),
        }
        print(
            f"Chronological hold-out ({len(test_df):,} rows): "
            f"RMSE={metrics['rmse']:.4f} | MAPE={metrics['mape']:.2f}%"
        )
        return metrics

    # ------------------------------------------------------------------
    # Recursive forecasting
    # ------------------------------------------------------------------
    def _build_future_features(
        self,
        history_wide: pd.DataFrame,
        price_last: pd.Series,
        future_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Assemble one day of features from the current history window.

        Lags and rolling statistics are read from the tail of ``history_wide``,
        which contains observed sales plus previously predicted days. This is
        exactly the same definition used during training, so no feature drift
        is introduced.
        """
        values = history_wide.to_numpy(dtype="float64")
        if values.shape[0] < MIN_HISTORY_DAYS:
            raise ValueError(
                f"need at least {MIN_HISTORY_DAYS} days of history to build "
                f"lag features, found {values.shape[0]}"
            )

        frame = pd.DataFrame(
            {
                "date": future_date,
                "store_id": history_wide.columns.get_level_values(0).astype(str),
                "sku_id": history_wide.columns.get_level_values(1).astype(str),
            }
        )
        frame["day_of_week"] = future_date.day_of_week
        frame["is_weekend"] = int(future_date.day_of_week >= 5)
        frame["day_of_month"] = future_date.day
        frame["month"] = future_date.month
        frame["lag_1"] = values[-1]
        frame["lag_7"] = values[-7]
        frame["lag_14"] = values[-14]
        frame["rolling_mean_7"] = values[-ROLLING_WINDOW:].mean(axis=0)
        frame["rolling_std_7"] = values[-ROLLING_WINDOW:].std(axis=0, ddof=1)
        # Price and promotion are not known for future days: carry the latest
        # observed price forward and assume no promotion.
        frame["unit_price"] = price_last.reindex(history_wide.columns).to_numpy(
            dtype="float64"
        )
        frame["promo_flag"] = 0
        return frame

    def predict_horizon(
        self, history_df: pd.DataFrame, horizon_days: int
    ) -> pd.DataFrame:
        """Recursively forecast ``horizon_days`` days after the last history date."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("forecaster is not fitted; call fit() first")

        _require_columns(history_df, [*ID_COLUMNS, TARGET_COLUMN], "history_df")
        horizon = int(horizon_days)
        if horizon <= 0:
            raise ValueError("horizon_days must be a positive integer")

        history = history_df.copy()
        history["date"] = pd.to_datetime(history["date"]).dt.normalize()

        last_date = history["date"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
        )

        history_wide = history.pivot_table(
            index="date",
            columns=GROUP_KEYS,
            values=TARGET_COLUMN,
            aggfunc="sum",
        )
        full_range = pd.date_range(
            start=history_wide.index.min(), end=history_wide.index.max(), freq="D"
        )
        # Gaps inside the observed window mean "no recorded sales" and are
        # treated as zero units, keeping the daily lag structure intact.
        history_wide = (
            history_wide.reindex(full_range).fillna(0.0).astype("float64")
        )

        if "unit_price" in history.columns:
            price_last = (
                history.sort_values("date")
                .groupby(GROUP_KEYS)["unit_price"]
                .last()
                .astype("float64")
            )
        else:
            price_last = pd.Series(0.0, index=history_wide.columns, dtype="float64")

        forecast_rows: list[pd.DataFrame] = []
        for future_date in future_dates:
            day_features = self._build_future_features(
                history_wide, price_last, future_date
            )
            predictions = self.predict(day_features)

            # Feed the prediction back so the next day's lags and rolling
            # statistics include it.
            history_wide.loc[future_date] = predictions

            day_forecast = day_features[ID_COLUMNS].copy()
            day_forecast["p10"] = predictions
            day_forecast["p50"] = predictions
            day_forecast["p90"] = predictions
            forecast_rows.append(day_forecast)

        forecasts = pd.concat(forecast_rows, ignore_index=True)
        forecasts = forecasts[FORECAST_COLUMNS].sort_values(
            ["date", "store_id", "sku_id"]
        )
        forecasts = forecasts.reset_index(drop=True)
        forecasts["date"] = pd.to_datetime(forecasts["date"]).dt.normalize()

        if forecasts.isna().any().any():
            raise ValueError("recursive forecast produced null values")
        return forecasts

    # ------------------------------------------------------------------
    # End-to-end entry point
    # ------------------------------------------------------------------
    def run(
        self,
        config: dict[str, Any] | None = None,
        features_path: str | Path | None = None,
        history_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Train, evaluate, forecast and write ``forecasts.parquet``."""
        config = config if config is not None else self.config
        raw_dir = resolve_path(config["paths"]["raw_dir"])
        processed_dir = resolve_path(config["paths"]["processed_dir"])

        features_path = (
            Path(features_path)
            if features_path is not None
            else processed_dir / "features.parquet"
        )
        history_path = (
            Path(history_path)
            if history_path is not None
            else raw_dir / "sales_history.parquet"
        )
        output_path = (
            Path(output_path)
            if output_path is not None
            else processed_dir / "forecasts.parquet"
        )

        if not features_path.is_file():
            raise FileNotFoundError(
                f"feature table not found at {features_path}; "
                "run src.data_pipeline.preprocessor first"
            )
        if not history_path.is_file():
            raise FileNotFoundError(f"sales history not found at {history_path}")

        features = pd.read_parquet(features_path)
        train, test = self.chronological_split(features)
        self.fit(train)
        metrics = self.evaluate(test)

        history = pd.read_parquet(history_path)
        forecasts = self.predict_horizon(history, self.horizon_days)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        forecasts.to_parquet(output_path, index=False)

        return {
            "rmse": metrics["rmse"],
            "mape": metrics["mape"],
            "forecasts": forecasts,
            "output_path": output_path,
        }


def main() -> None:
    config = load_config()
    forecaster = XGBoostPointForecaster(config)
    result = forecaster.run(config)

    forecasts = result["forecasts"]
    print(
        f"Forecasts written to {result['output_path']} "
        f"({len(forecasts):,} rows, {forecasts['date'].nunique()} future days)"
    )
    print(
        f"  horizon: {forecasts['date'].min().date()} -> "
        f"{forecasts['date'].max().date()}"
    )


if __name__ == "__main__":
    main()
