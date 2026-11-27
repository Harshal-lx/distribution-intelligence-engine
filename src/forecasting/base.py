"""Abstract forecasting interface shared by all demand models.

The interface is intentionally small: a model is trained on a feature frame,
scored on a strictly later hold-out window, and asked to produce a recursive
multi-day forecast from raw history. Implementations must never shuffle or
randomly split time-series data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

FORECAST_COLUMNS = ["date", "store_id", "sku_id", "p10", "p50", "p90"]


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error between two equally sized arrays."""
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same shape")
    if actual.size == 0:
        raise ValueError("cannot compute RMSE on an empty array")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error, ignoring zero actuals.

    Zero demand days make the percentage undefined, so they are excluded from
    the mean instead of producing ``inf``. When every actual is zero the error
    is reported as ``0.0`` (a perfect forecast of no demand).
    """
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same shape")
    if actual.size == 0:
        raise ValueError("cannot compute MAPE on an empty array")

    non_zero = actual != 0.0
    if not non_zero.any():
        return 0.0
    percentage_errors = np.abs(actual[non_zero] - predicted[non_zero]) / np.abs(
        actual[non_zero]
    )
    return float(np.mean(percentage_errors) * 100.0)


class BaseForecaster(ABC):
    """Common contract for point and probabilistic demand forecasters."""

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseForecaster":
        """Train the model on a feature frame and return ``self``."""

    @abstractmethod
    def evaluate(self, test_df: pd.DataFrame) -> dict[str, float]:
        """Score the fitted model on a chronological hold-out set.

        Returns a mapping with at least the ``rmse`` and ``mape`` keys.
        """

    @abstractmethod
    def predict_horizon(
        self, history_df: pd.DataFrame, horizon_days: int
    ) -> pd.DataFrame:
        """Forecast ``horizon_days`` days after the last date in ``history_df``.

        Returns a frame with the ``forecasts.parquet`` contract columns:
        ``date``, ``store_id``, ``sku_id``, ``p10``, ``p50``, ``p90``.
        """
