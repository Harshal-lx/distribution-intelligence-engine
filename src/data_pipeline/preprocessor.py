"""Feature engineering pipeline for the distribution intelligence engine.

Reads ``sales_history.parquet`` from ``paths.raw_dir``, engineers leakage-free
time-series features per ``(store_id, sku_id)`` series, and writes
``features.parquet`` to ``paths.processed_dir``.

Every lag and rolling feature is shifted strictly backward in time by at least
one day, so a row for day ``t`` only contains information that was available on
day ``t - 1``. Rolling statistics are computed inside each series group so that
no information can leak between stores or SKUs.

Run directly with::

    python -m src.data_pipeline.preprocessor
    # or
    python src/data_pipeline/preprocessor.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

SALES_COLUMNS = [
    "date",
    "store_id",
    "sku_id",
    "units_sold",
    "unit_price",
    "promo_flag",
]
GROUP_KEYS = ["store_id", "sku_id"]
LAG_DAYS = (1, 7, 14)
ROLLING_WINDOW = 7

CALENDAR_COLUMNS = ["day_of_week", "is_weekend", "day_of_month", "month"]
FEATURE_COLUMNS = [
    *SALES_COLUMNS,
    *CALENDAR_COLUMNS,
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
]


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


def _validate_sales_frame(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Validate the sales contract and return a normalised copy."""
    _require_columns(sales_df, SALES_COLUMNS, "sales_history")

    sales = sales_df[SALES_COLUMNS].copy()
    sales["date"] = pd.to_datetime(sales["date"]).dt.normalize()

    null_columns = [
        column for column in SALES_COLUMNS if sales[column].isna().any()
    ]
    if null_columns:
        raise ValueError(
            f"sales_history contains null values in columns: {null_columns}"
        )
    if (sales["units_sold"] < 0).any():
        raise ValueError("sales_history contains negative units_sold values")

    # Lag features are calendar based, so every series must be on a dense daily
    # grid. A gap would make ``lag_1`` skip days and silently distort the data.
    coverage = sales.groupby(GROUP_KEYS, sort=False)["date"].agg(
        ["min", "max", "nunique"]
    )
    expected_days = (coverage["max"] - coverage["min"]).dt.days + 1
    gapped = coverage.loc[coverage["nunique"] != expected_days]
    if not gapped.empty:
        example = gapped.head(5).index.tolist()
        raise ValueError(
            "sales_history must contain one row per store/SKU/day; missing "
            f"dates found for series such as {example}"
        )

    return sales


def build_features(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer calendar, lag and rolling features from raw sales history.

    Parameters
    ----------
    sales_df:
        Frame matching the ``sales_history.parquet`` contract.

    Returns
    -------
    pandas.DataFrame
        One row per store/SKU/day with calendar, lag and rolling features.
        Rows without a complete look-back window are dropped.
    """
    sales = _validate_sales_frame(sales_df)
    sales = sales.sort_values([*GROUP_KEYS, "date"]).reset_index(drop=True)

    # --- Calendar features -------------------------------------------------
    sales["day_of_week"] = sales["date"].dt.day_of_week.astype("int8")
    sales["is_weekend"] = (sales["day_of_week"] >= 5).astype("int8")
    sales["day_of_month"] = sales["date"].dt.day.astype("int8")
    sales["month"] = sales["date"].dt.month.astype("int8")

    # --- Lag features (per series, strictly backward looking) --------------
    grouped = sales.groupby(GROUP_KEYS, sort=False)["units_sold"]
    for lag in LAG_DAYS:
        sales[f"lag_{lag}"] = grouped.shift(lag)

    # --- Rolling features (per series, shifted by one day) -----------------
    # ``transform`` keeps the original index and applies the window inside each
    # (store_id, sku_id) group, so no observations cross series boundaries.
    sales["rolling_mean_7"] = grouped.transform(
        lambda series: series.shift(1).rolling(ROLLING_WINDOW).mean()
    )
    sales["rolling_std_7"] = grouped.transform(
        lambda series: series.shift(1).rolling(ROLLING_WINDOW).std()
    )

    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
        "rolling_std_7",
    ]
    features = sales.dropna(subset=feature_columns).reset_index(drop=True)
    return features[FEATURE_COLUMNS]


def run_preprocessing(
    config: dict[str, Any] | None = None,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load raw sales, build features and write ``features.parquet``."""
    config = config if config is not None else load_config()
    source_dir = (
        Path(raw_dir) if raw_dir is not None else resolve_path(config["paths"]["raw_dir"])
    )
    target_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else resolve_path(config["paths"]["processed_dir"])
    )

    sales_path = source_dir / "sales_history.parquet"
    if not sales_path.is_file():
        raise FileNotFoundError(
            f"sales history not found at {sales_path}; "
            "run src.data_pipeline.generator first"
        )

    features = build_features(pd.read_parquet(sales_path))

    target_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(target_dir / "features.parquet", index=False)
    return features


def main() -> None:
    config = load_config()
    features = run_preprocessing(config)
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    print(f"Feature table written to {processed_dir / 'features.parquet'}")
    print(f"  rows: {len(features):,} | columns: {len(features.columns)}")
    print(f"  date range: {features['date'].min().date()} -> {features['date'].max().date()}")


if __name__ == "__main__":
    main()
