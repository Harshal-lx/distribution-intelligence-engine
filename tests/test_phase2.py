"""Phase 2 tests: feature engineering, XGBoost forecaster and risk engine."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline.generator import generate_all, load_config, resolve_path
from src.data_pipeline.preprocessor import (
    FEATURE_COLUMNS,
    build_features,
    run_preprocessing,
)
from src.forecasting.base import FORECAST_COLUMNS, mape, rmse
from src.forecasting.xgboost_model import XGBoostPointForecaster
from src.optimization.risk_engine import (
    STORE_RISK_COLUMNS,
    WAREHOUSE_RISK_COLUMNS,
    compute_store_risk,
    compute_warehouse_expiry_risk,
    run_risk_engine,
)

GROUP_KEYS = ["store_id", "sku_id"]


@pytest.fixture(scope="module")
def phase2_config(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Small, fast end-to-end config whose outputs live in a temporary dir."""
    config = copy.deepcopy(load_config())
    temp_dir = tmp_path_factory.mktemp("phase2")
    config["simulation"].update(
        {
            "num_warehouses": 2,
            "num_stores": 3,
            "num_skus": 4,
            "history_days": 60,
            "random_seed": 7,
        }
    )
    config["paths"]["raw_dir"] = str(temp_dir / "raw")
    config["paths"]["processed_dir"] = str(temp_dir / "processed")
    config["paths"]["outputs_dir"] = str(temp_dir / "outputs")
    config["forecasting"]["horizon_days"] = 7
    config["forecasting"]["test_days"] = 14

    generate_all(config)
    run_preprocessing(config)
    return config


@pytest.fixture(scope="module")
def forecaster_result(phase2_config: dict) -> dict:
    """Train, evaluate and persist forecasts once for the whole module."""
    forecaster = XGBoostPointForecaster(phase2_config)
    return forecaster.run(phase2_config)


# ---------------------------------------------------------------------------
# Task 1: feature engineering / no data leakage
# ---------------------------------------------------------------------------
def test_features_have_no_data_leakage(phase2_config: dict) -> None:
    raw_dir = resolve_path(phase2_config["paths"]["raw_dir"])
    processed_dir = resolve_path(phase2_config["paths"]["processed_dir"])

    features = pd.read_parquet(processed_dir / "features.parquet")
    sales = pd.read_parquet(raw_dir / "sales_history.parquet")

    assert list(features.columns) == FEATURE_COLUMNS
    assert not features.isna().any().any()

    # lag_1 on day t must equal observed units_sold on day t - 1.
    previous = sales[["date", *GROUP_KEYS, "units_sold"]].copy()
    previous["date"] = pd.to_datetime(previous["date"]) + pd.Timedelta(days=1)
    merged = features.merge(
        previous,
        on=["date", *GROUP_KEYS],
        how="left",
        suffixes=("", "_previous"),
        validate="one_to_one",
    )
    assert merged["units_sold_previous"].notna().all()
    pd.testing.assert_series_equal(
        merged["lag_1"].reset_index(drop=True),
        merged["units_sold_previous"].astype("float64").reset_index(drop=True),
        check_names=False,
    )

    # rolling_mean_7 on day t must equal the mean of days t-7 .. t-1 only.
    ordered = sales.sort_values([*GROUP_KEYS, "date"]).copy()
    ordered["expected_rolling_mean_7"] = ordered.groupby(GROUP_KEYS, sort=False)[
        "units_sold"
    ].transform(lambda series: series.shift(1).rolling(7).mean())

    rolling = features.merge(
        ordered[["date", *GROUP_KEYS, "expected_rolling_mean_7"]],
        on=["date", *GROUP_KEYS],
        how="left",
        validate="one_to_one",
    )
    assert rolling["expected_rolling_mean_7"].notna().all()
    assert np.allclose(
        rolling["rolling_mean_7"], rolling["expected_rolling_mean_7"]
    )

    # The first 14 observations of every series cannot form a complete row.
    first_feature_date = features.groupby(GROUP_KEYS)["date"].min()
    first_sales_date = sales.groupby(GROUP_KEYS)["date"].min()
    offsets = (first_feature_date - first_sales_date).dt.days
    assert (offsets == 14).all()


def test_feature_builder_is_deterministic(phase2_config: dict) -> None:
    raw_dir = resolve_path(phase2_config["paths"]["raw_dir"])
    sales = pd.read_parquet(raw_dir / "sales_history.parquet")

    first = build_features(sales)
    second = build_features(sales.sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Task 2: chronological split and forecast contract
# ---------------------------------------------------------------------------
def test_chronological_split_is_strictly_by_date(phase2_config: dict) -> None:
    processed_dir = resolve_path(phase2_config["paths"]["processed_dir"])
    features = pd.read_parquet(processed_dir / "features.parquet")

    forecaster = XGBoostPointForecaster(phase2_config)
    train, test = forecaster.chronological_split(features)

    test_days = int(phase2_config["forecasting"]["test_days"])
    assert train["date"].max() < test["date"].min()
    assert test["date"].nunique() == test_days
    assert set(train["date"]).isdisjoint(set(test["date"]))


def test_forecasts_have_exact_schema_and_full_horizon(
    phase2_config: dict, forecaster_result: dict
) -> None:
    processed_dir = resolve_path(phase2_config["paths"]["processed_dir"])
    raw_dir = resolve_path(phase2_config["paths"]["raw_dir"])

    forecasts = pd.read_parquet(processed_dir / "forecasts.parquet")
    sales = pd.read_parquet(raw_dir / "sales_history.parquet")
    horizon = int(phase2_config["forecasting"]["horizon_days"])

    assert list(forecasts.columns) == FORECAST_COLUMNS
    assert not forecasts.isna().any().any()
    assert (forecasts[["p10", "p50", "p90"]] >= 0).all().all()

    # Point model: all quantiles collapse onto the point forecast.
    assert (forecasts["p10"] == forecasts["p50"]).all()
    assert (forecasts["p50"] == forecasts["p90"]).all()

    expected_dates = pd.date_range(
        start=pd.to_datetime(sales["date"]).max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )
    assert forecasts["date"].nunique() == horizon
    assert list(forecasts["date"].drop_duplicates().sort_values()) == list(
        expected_dates
    )

    series_count = sales.groupby(GROUP_KEYS).ngroups
    assert len(forecasts) == series_count * horizon
    assert (forecasts.groupby(GROUP_KEYS)["date"].nunique() == horizon).all()
    assert forecaster_result["rmse"] >= 0
    assert forecaster_result["mape"] >= 0


def test_mape_ignores_zero_actuals() -> None:
    actual = np.array([0.0, 10.0, 20.0])
    predicted = np.array([5.0, 12.0, 20.0])
    # Zero actual is skipped; errors are 20% and 0% over the remaining rows.
    assert mape(actual, predicted) == pytest.approx(10.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(29.0 / 3.0))


# ---------------------------------------------------------------------------
# Task 3: risk engine
# ---------------------------------------------------------------------------
def _risk_inputs(
    current_stock: int = 5,
    daily_demand: float = 10.0,
    lead_time: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reference = pd.Timestamp("2026-01-01")
    dates = pd.date_range(reference + pd.Timedelta(days=1), periods=7, freq="D")
    forecasts = pd.DataFrame(
        {
            "date": dates,
            "store_id": "ST001",
            "sku_id": "SKU001",
            "p10": daily_demand,
            "p50": daily_demand,
            "p90": daily_demand,
        }
    )
    store_inventory = pd.DataFrame(
        [
            {
                "store_id": "ST001",
                "sku_id": "SKU001",
                "current_stock": current_stock,
                "max_storage_capacity": 500,
            }
        ]
    )
    transport = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "store_id": "ST001",
                "cost_per_unit": 3.0,
                "lead_time_days": lead_time,
                "route_capacity": 500,
            },
            {
                "warehouse_id": "WH002",
                "store_id": "ST001",
                "cost_per_unit": 5.0,
                "lead_time_days": lead_time + 2,
                "route_capacity": 500,
            },
        ]
    )
    return forecasts, store_inventory, transport


def test_store_with_short_cover_is_flagged_for_stockout() -> None:
    forecasts, store_inventory, transport = _risk_inputs(
        current_stock=5, daily_demand=10.0, lead_time=2
    )

    risk = compute_store_risk(forecasts, store_inventory, transport)

    assert list(risk.columns) == STORE_RISK_COLUMNS
    row = risk.iloc[0]
    assert row["avg_daily_demand"] == pytest.approx(10.0)
    assert row["days_of_cover"] == pytest.approx(0.5)
    assert row["min_lead_time"] == 2
    assert bool(row["stockout_risk"]) is True


def test_store_with_healthy_cover_is_not_flagged() -> None:
    forecasts, store_inventory, transport = _risk_inputs(
        current_stock=100, daily_demand=10.0, lead_time=2
    )

    risk = compute_store_risk(forecasts, store_inventory, transport)

    row = risk.iloc[0]
    assert row["days_of_cover"] == pytest.approx(10.0)
    assert bool(row["stockout_risk"]) is False


def test_zero_demand_series_has_infinite_cover() -> None:
    forecasts, store_inventory, transport = _risk_inputs(daily_demand=0.0)

    risk = compute_store_risk(forecasts, store_inventory, transport)

    assert risk.iloc[0]["days_of_cover"] == pytest.approx(999.0)
    assert bool(risk.iloc[0]["stockout_risk"]) is False


def test_warehouse_batches_expiring_within_horizon_are_flagged() -> None:
    reference = pd.Timestamp("2026-01-01")
    batches = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "sku_id": "SKU001",
                "batch_id": "B001-001-01",
                "quantity_on_hand": 100,
                "expiry_date": reference + pd.Timedelta(days=3),
            },
            {
                "warehouse_id": "WH001",
                "sku_id": "SKU001",
                "batch_id": "B001-001-02",
                "quantity_on_hand": 100,
                "expiry_date": reference + pd.Timedelta(days=30),
            },
        ]
    )

    risk = compute_warehouse_expiry_risk(
        batches, planning_horizon_days=7, reference_date=reference
    )

    assert list(risk.columns) == WAREHOUSE_RISK_COLUMNS
    by_batch = risk.set_index("batch_id")
    assert by_batch.loc["B001-001-01", "days_to_expiry"] == 3
    assert bool(by_batch.loc["B001-001-01", "expiry_risk"]) is True
    assert bool(by_batch.loc["B001-001-02", "expiry_risk"]) is False


def test_risk_engine_runs_end_to_end(
    phase2_config: dict, forecaster_result: dict
) -> None:
    risk = run_risk_engine(phase2_config)

    assert set(risk) == {"store_risk", "warehouse_risk"}
    store_risk = risk["store_risk"]
    warehouse_risk = risk["warehouse_risk"]

    assert list(store_risk.columns) == STORE_RISK_COLUMNS
    assert list(warehouse_risk.columns) == WAREHOUSE_RISK_COLUMNS
    assert not store_risk.empty
    assert not warehouse_risk.empty
    assert store_risk["stockout_risk"].dtype == bool
    assert warehouse_risk["expiry_risk"].dtype == bool

    # Every store/SKU pair from the forecast and inventory inputs is covered.
    processed_dir = resolve_path(phase2_config["paths"]["processed_dir"])
    raw_dir = resolve_path(phase2_config["paths"]["raw_dir"])
    forecasts = pd.read_parquet(processed_dir / "forecasts.parquet")
    store_inventory = pd.read_parquet(raw_dir / "store_inventory.parquet")

    expected_pairs = set(
        map(tuple, forecasts[GROUP_KEYS].drop_duplicates().to_numpy())
    ) | set(map(tuple, store_inventory[GROUP_KEYS].drop_duplicates().to_numpy()))
    actual_pairs = set(map(tuple, store_risk[GROUP_KEYS].to_numpy()))
    assert actual_pairs == expected_pairs
