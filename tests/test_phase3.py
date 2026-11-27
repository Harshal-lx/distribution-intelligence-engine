"""Phase 3 tests: FEFO-constrained LP optimizer versus the naive baseline."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.data_pipeline.generator import generate_all, load_config, resolve_path
from src.optimization.baseline import (
    DISPATCH_COLUMNS,
    build_demand_forecast,
    evaluate_plan,
    naive_allocate,
)
from src.optimization.lp_optimizer import solve_fefo_lp

CAPACITY_TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def phase3_config(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Full generated dataset (default simulation size) in a temp directory."""
    config = copy.deepcopy(load_config())
    temp_dir = tmp_path_factory.mktemp("phase3")
    config["paths"]["raw_dir"] = str(temp_dir / "raw")
    config["paths"]["processed_dir"] = str(temp_dir / "processed")
    config["paths"]["outputs_dir"] = str(temp_dir / "outputs")
    generate_all(config)
    return config


@pytest.fixture(scope="module")
def phase3_data(phase3_config: dict) -> dict:
    """Load the generated dataset and derive a 7-day store/SKU demand frame."""
    raw_dir = resolve_path(phase3_config["paths"]["raw_dir"])
    sales = pd.read_parquet(raw_dir / "sales_history.parquet")
    horizon = int(phase3_config["optimization"]["planning_horizon_days"])
    reference_date = pd.to_datetime(sales["date"]).max()

    return {
        "sales": sales,
        "warehouse_inventory": pd.read_parquet(
            raw_dir / "warehouse_inventory.parquet"
        ),
        "store_inventory": pd.read_parquet(raw_dir / "store_inventory.parquet"),
        "transport": pd.read_parquet(raw_dir / "transport_matrix.parquet"),
        "demand": build_demand_forecast(
            sales, horizon_days=horizon, reference_date=reference_date
        ),
        "reference_date": reference_date,
    }


@pytest.fixture(scope="module")
def lp_plan(phase3_config: dict, phase3_data: dict) -> pd.DataFrame:
    return solve_fefo_lp(
        demand_df=phase3_data["demand"],
        warehouse_inv_df=phase3_data["warehouse_inventory"],
        store_inv_df=phase3_data["store_inventory"],
        transport_df=phase3_data["transport"],
        config=phase3_config,
        reference_date=phase3_data["reference_date"],
    )


@pytest.fixture(scope="module")
def baseline_plan(phase3_config: dict, phase3_data: dict) -> pd.DataFrame:
    return naive_allocate(
        warehouse_inv_df=phase3_data["warehouse_inventory"],
        demand_df=phase3_data["demand"],
        store_inv_df=phase3_data["store_inventory"],
        config=phase3_config,
    )


def _evaluate(plan: pd.DataFrame, config: dict, data: dict) -> dict:
    return evaluate_plan(
        plan,
        data["demand"],
        data["warehouse_inventory"],
        data["transport"],
        config,
        store_inv_df=data["store_inventory"],
        reference_date=data["reference_date"],
    )


# ---------------------------------------------------------------------------
# Task 1: zero expired in transit
# ---------------------------------------------------------------------------
def test_lp_plan_has_exact_dispatch_schema(lp_plan: pd.DataFrame) -> None:
    assert list(lp_plan.columns) == DISPATCH_COLUMNS
    assert (lp_plan["ship_qty"] > 1e-6).all()


def test_lp_plan_has_zero_expired_in_transit(
    phase3_config: dict, phase3_data: dict, lp_plan: pd.DataFrame
) -> None:
    kpis = _evaluate(lp_plan, phase3_config, phase3_data)

    assert kpis["expired_in_transit_units"] == 0.0
    # The plan is non-trivial, so this is not passing by shipping nothing.
    assert lp_plan["ship_qty"].sum() > 0


# ---------------------------------------------------------------------------
# Task 2: strict FEFO ordering on a controlled two-batch example
# ---------------------------------------------------------------------------
def test_solver_ships_near_expiry_batch_first() -> None:
    config = copy.deepcopy(load_config())
    reference_date = pd.Timestamp("2026-01-01")

    demand = pd.DataFrame(
        [{"store_id": "ST001", "sku_id": "SKU001", "demand_units": 60.0}]
    )
    store_inventory = pd.DataFrame(
        [
            {
                "store_id": "ST001",
                "sku_id": "SKU001",
                "current_stock": 0,
                "max_storage_capacity": 500,
            }
        ]
    )
    warehouse_inventory = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "sku_id": "SKU001",
                "batch_id": "BATCH-A",
                "quantity_on_hand": 50,
                "expiry_date": reference_date + pd.Timedelta(days=5),
            },
            {
                "warehouse_id": "WH001",
                "sku_id": "SKU001",
                "batch_id": "BATCH-B",
                "quantity_on_hand": 50,
                "expiry_date": reference_date + pd.Timedelta(days=30),
            },
        ]
    )
    transport = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "store_id": "ST001",
                "cost_per_unit": 1.0,
                "lead_time_days": 1,
                "route_capacity": 500,
            }
        ]
    )

    plan = solve_fefo_lp(
        demand_df=demand,
        warehouse_inv_df=warehouse_inventory,
        store_inv_df=store_inventory,
        transport_df=transport,
        config=config,
        reference_date=reference_date,
    )

    shipped = plan.groupby("batch_id")["ship_qty"].sum()
    assert shipped.get("BATCH-A", 0.0) == pytest.approx(50.0)
    assert shipped.get("BATCH-B", 0.0) == pytest.approx(10.0)
    assert plan["ship_qty"].sum() == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# Task 3: capacity and supply limits
# ---------------------------------------------------------------------------
def test_lp_plan_respects_batch_supply(
    lp_plan: pd.DataFrame, phase3_data: dict
) -> None:
    shipped = (
        lp_plan.groupby(
            ["warehouse_id", "sku_id", "batch_id"], as_index=False
        )["ship_qty"]
        .sum()
        .merge(
            phase3_data["warehouse_inventory"][
                ["warehouse_id", "sku_id", "batch_id", "quantity_on_hand"]
            ],
            on=["warehouse_id", "sku_id", "batch_id"],
            how="left",
            validate="many_to_one",
        )
    )

    assert shipped["quantity_on_hand"].notna().all()
    assert (
        shipped["ship_qty"] <= shipped["quantity_on_hand"] + CAPACITY_TOLERANCE
    ).all()


def test_lp_plan_respects_route_capacity(
    lp_plan: pd.DataFrame, phase3_data: dict
) -> None:
    shipped = (
        lp_plan.groupby(["warehouse_id", "store_id"], as_index=False)["ship_qty"]
        .sum()
        .merge(
            phase3_data["transport"][
                ["warehouse_id", "store_id", "route_capacity"]
            ],
            on=["warehouse_id", "store_id"],
            how="left",
            validate="many_to_one",
        )
    )

    assert shipped["route_capacity"].notna().all()
    assert (
        shipped["ship_qty"] <= shipped["route_capacity"] + CAPACITY_TOLERANCE
    ).all()


# ---------------------------------------------------------------------------
# Task 4: LP beats the naive baseline
# ---------------------------------------------------------------------------
def test_lp_beats_naive_baseline(
    phase3_config: dict,
    phase3_data: dict,
    lp_plan: pd.DataFrame,
    baseline_plan: pd.DataFrame,
) -> None:
    lp_kpis = _evaluate(lp_plan, phase3_config, phase3_data)
    baseline_kpis = _evaluate(baseline_plan, phase3_config, phase3_data)

    assert (
        lp_kpis["total_objective_cost"]
        < baseline_kpis["total_objective_cost"]
    )
    assert lp_kpis["expired_in_transit_units"] == 0.0
    assert baseline_kpis["expired_in_transit_units"] > 0.0
