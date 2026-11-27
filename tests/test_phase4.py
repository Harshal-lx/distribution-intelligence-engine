"""Phase 4 tests: what-if scenario simulator."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.data_pipeline.generator import generate_all, load_config, resolve_path
from src.optimization.baseline import (
    DISPATCH_COLUMNS,
    KPI_KEYS,
    build_demand_forecast,
)
from src.simulation.what_if import COMPARISON_KPI_ORDER, run_scenario

EXPECTED_KEYS = {
    "lp_dispatch",
    "baseline_dispatch",
    "lp_kpis",
    "baseline_kpis",
    "comparison_df",
}


def _synthetic_forecasts(
    sales: pd.DataFrame, horizon_days: int
) -> pd.DataFrame:
    """Turn the last ``horizon_days`` of sales into a forecast-contract frame."""
    last_date = pd.to_datetime(sales["date"]).max()
    demand = build_demand_forecast(
        sales, horizon_days=horizon_days, reference_date=last_date
    )
    future_dates = pd.date_range(
        last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D"
    )

    frames: list[pd.DataFrame] = []
    for forecast_date in future_dates:
        day = demand[["store_id", "sku_id"]].copy()
        day["date"] = forecast_date
        day["p50"] = demand["demand_units"].astype("float64") / horizon_days
        frames.append(day[["date", "store_id", "sku_id", "p50"]])

    forecasts = pd.concat(frames, ignore_index=True)
    forecasts["p10"] = forecasts["p50"] * 0.8
    forecasts["p90"] = forecasts["p50"] * 1.2
    return forecasts[["date", "store_id", "sku_id", "p10", "p50", "p90"]]


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A small generated network plus synthetic forecasts, fully in memory."""
    config = copy.deepcopy(load_config())
    temp_dir = tmp_path_factory.mktemp("phase4")
    config["simulation"].update(
        {
            "num_warehouses": 3,
            "num_stores": 4,
            "num_skus": 4,
            "history_days": 90,
            "random_seed": 13,
        }
    )
    config["paths"]["raw_dir"] = str(temp_dir / "raw")
    config["paths"]["processed_dir"] = str(temp_dir / "processed")
    config["paths"]["outputs_dir"] = str(temp_dir / "outputs")
    generate_all(config)

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    raw_data = {
        name: pd.read_parquet(raw_dir / f"{name}.parquet")
        for name in (
            "sales_history",
            "warehouse_inventory",
            "transport_matrix",
            "store_inventory",
        )
    }
    forecasts = _synthetic_forecasts(
        raw_data["sales_history"],
        horizon_days=int(config["optimization"]["planning_horizon_days"]),
    )

    return {
        "config": config,
        "raw_data": raw_data,
        "forecasts": forecasts,
        "config_before": copy.deepcopy(config),
        "raw_before": {
            name: frame.copy(deep=True) for name, frame in raw_data.items()
        },
        "forecasts_before": forecasts.copy(deep=True),
    }


@pytest.fixture(scope="module")
def default_result(setup: dict) -> dict:
    return run_scenario(setup["raw_data"], setup["forecasts"], setup["config"])


# ---------------------------------------------------------------------------
# 1. Warehouse outage removes all shipments from that warehouse
# ---------------------------------------------------------------------------
def test_disabled_warehouse_ships_zero_units(setup: dict) -> None:
    inventory = setup["raw_data"]["warehouse_inventory"]
    disabled_warehouse = sorted(inventory["warehouse_id"].astype(str).unique())[0]

    # The test is only meaningful if the warehouse actually held stock.
    original_stock = inventory.loc[
        inventory["warehouse_id"].astype(str) == disabled_warehouse,
        "quantity_on_hand",
    ].sum()
    assert original_stock > 0

    result = run_scenario(
        setup["raw_data"],
        setup["forecasts"],
        setup["config"],
        disabled_warehouses=[disabled_warehouse],
    )

    dispatch = result["lp_dispatch"]
    shipped_from_outage = dispatch.loc[
        dispatch["warehouse_id"].astype(str) == disabled_warehouse, "ship_qty"
    ].sum()

    assert shipped_from_outage == 0.0
    # The rest of the network still serves demand.
    assert dispatch["ship_qty"].sum() > 0

    # The outage is simulated on a copy; source inventory keeps its stock.
    assert (
        setup["raw_data"]["warehouse_inventory"]
        .loc[
            setup["raw_data"]["warehouse_inventory"]["warehouse_id"].astype(str)
            == disabled_warehouse,
            "quantity_on_hand",
        ]
        .sum()
        == original_stock
    )


# ---------------------------------------------------------------------------
# 2. Demand spike raises pressure without mutating the inputs
# ---------------------------------------------------------------------------
def test_demand_spike_increases_pressure_without_mutation(
    setup: dict, default_result: dict
) -> None:
    spiked_result = run_scenario(
        setup["raw_data"],
        setup["forecasts"],
        setup["config"],
        demand_multiplier=1.5,
    )

    default_shortage = default_result["lp_kpis"]["total_shortage_units"]
    spiked_shortage = spiked_result["lp_kpis"]["total_shortage_units"]
    default_shipped = default_result["baseline_dispatch"]["ship_qty"].sum()
    spiked_shipped = spiked_result["baseline_dispatch"]["ship_qty"].sum()

    assert spiked_shortage > default_shortage or spiked_shipped > default_shipped
    assert spiked_result["lp_dispatch"]["ship_qty"].sum() >= 0

    # Inputs were not mutated by either run.
    pd.testing.assert_frame_equal(
        setup["forecasts"], setup["forecasts_before"]
    )
    for name, before in setup["raw_before"].items():
        pd.testing.assert_frame_equal(setup["raw_data"][name], before)
    assert setup["config"] == setup["config_before"]


# ---------------------------------------------------------------------------
# 3. Default scenario contract
# ---------------------------------------------------------------------------
def test_default_scenario_returns_expected_contract(default_result: dict) -> None:
    assert EXPECTED_KEYS.issubset(default_result.keys())

    for dispatch_key in ("lp_dispatch", "baseline_dispatch"):
        dispatch = default_result[dispatch_key]
        assert list(dispatch.columns) == DISPATCH_COLUMNS
        assert (dispatch["ship_qty"] >= 0).all()

    for kpi_key in ("lp_kpis", "baseline_kpis"):
        assert set(default_result[kpi_key]) == set(KPI_KEYS)

    comparison = default_result["comparison_df"]
    assert len(comparison) == len(COMPARISON_KPI_ORDER)
    assert set(comparison["kpi"]) == set(COMPARISON_KPI_ORDER)
    assert {
        "kpi",
        "label",
        "fefo_lp",
        "naive_baseline",
        "delta",
        "delta_pct",
        "preferred",
    }.issubset(comparison.columns)

    # Delta is consistently LP minus baseline.
    for row in comparison.itertuples(index=False):
        assert row.delta == pytest.approx(row.fefo_lp - row.naive_baseline)
        assert row.preferred in {"FEFO LP", "Naive Baseline", "Tie"}


# ---------------------------------------------------------------------------
# 4. Guardrail: unknown warehouse IDs fail loudly (no silent no-op)
# ---------------------------------------------------------------------------
def test_unknown_disabled_warehouse_raises(setup: dict) -> None:
    with pytest.raises(ValueError, match="unknown warehouse_id"):
        run_scenario(
            setup["raw_data"],
            setup["forecasts"],
            setup["config"],
            disabled_warehouses=["WH_DOES_NOT_EXIST"],
        )
