"""Phase 1 tests: synthetic generator and naive baseline allocator."""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest

from src.data_pipeline.generator import (
    SALES_COLUMNS,
    STORE_INVENTORY_COLUMNS,
    TRANSPORT_COLUMNS,
    WAREHOUSE_COLUMNS,
    generate_all,
    load_config,
    resolve_path,
)
from src.optimization.baseline import (
    DISPATCH_COLUMNS,
    KPI_KEYS,
    build_demand_forecast,
    evaluate_plan,
    load_raw_data,
    naive_allocate,
    run_naive_baseline,
)

EXPECTED_SCHEMAS = {
    "sales_history": SALES_COLUMNS,
    "warehouse_inventory": WAREHOUSE_COLUMNS,
    "transport_matrix": TRANSPORT_COLUMNS,
    "store_inventory": STORE_INVENTORY_COLUMNS,
}


@pytest.fixture(scope="module")
def phase1_config(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Small, fast config whose outputs live in a temporary directory."""
    config = copy.deepcopy(load_config())
    temp_dir = tmp_path_factory.mktemp("phase1")
    config["simulation"].update(
        {
            "num_warehouses": 2,
            "num_stores": 4,
            "num_skus": 5,
            "history_days": 60,
            "random_seed": 7,
        }
    )
    config["paths"]["raw_dir"] = str(temp_dir / "raw")
    config["paths"]["processed_dir"] = str(temp_dir / "processed")
    config["paths"]["outputs_dir"] = str(temp_dir / "outputs")
    generate_all(config)
    return config


@pytest.mark.parametrize("dataset_name", sorted(EXPECTED_SCHEMAS))
def test_raw_parquet_files_have_exact_schema_and_no_nulls(
    phase1_config: dict, dataset_name: str
) -> None:
    raw_dir = resolve_path(phase1_config["paths"]["raw_dir"])
    path = raw_dir / f"{dataset_name}.parquet"

    assert path.is_file(), f"missing generated file: {path}"
    frame = pd.read_parquet(path)

    assert list(frame.columns) == EXPECTED_SCHEMAS[dataset_name]
    assert not frame.isna().any().any(), f"null values found in {dataset_name}"
    assert len(frame) > 0


def test_generated_values_are_non_negative(phase1_config: dict) -> None:
    raw_dir = resolve_path(phase1_config["paths"]["raw_dir"])

    sales = pd.read_parquet(raw_dir / "sales_history.parquet")
    inventory = pd.read_parquet(raw_dir / "warehouse_inventory.parquet")
    transport = pd.read_parquet(raw_dir / "transport_matrix.parquet")
    store_inventory = pd.read_parquet(raw_dir / "store_inventory.parquet")

    assert (sales["units_sold"] >= 0).all()
    assert (inventory["quantity_on_hand"] >= 0).all()
    assert (transport["route_capacity"] > 0).all()
    assert (store_inventory["current_stock"] >= 0).all()
    assert (
        store_inventory["max_storage_capacity"]
        >= store_inventory["current_stock"]
    ).all()

    # The generated sales window should end on the most recent date.
    assert sales["date"].nunique() == phase1_config["simulation"]["history_days"]


def test_naive_baseline_runs_and_respects_batch_stock(phase1_config: dict) -> None:
    data = load_raw_data(phase1_config)
    horizon = int(phase1_config["optimization"]["planning_horizon_days"])
    reference_date = pd.to_datetime(data["sales_history"]["date"]).max()

    demand = build_demand_forecast(
        data["sales_history"], horizon_days=horizon, reference_date=reference_date
    )
    dispatch = naive_allocate(
        warehouse_inv_df=data["warehouse_inventory"],
        demand_df=demand,
        store_inv_df=data["store_inventory"],
        config=phase1_config,
    )

    assert list(dispatch.columns) == DISPATCH_COLUMNS
    assert not dispatch.empty
    assert (dispatch["ship_qty"] > 0).all()

    shipped_by_batch = (
        dispatch.groupby(["warehouse_id", "batch_id", "sku_id"], as_index=False)[
            "ship_qty"
        ]
        .sum()
        .merge(
            data["warehouse_inventory"][
                ["warehouse_id", "batch_id", "sku_id", "quantity_on_hand"]
            ],
            on=["warehouse_id", "batch_id", "sku_id"],
            how="left",
            validate="many_to_one",
        )
    )
    assert shipped_by_batch["quantity_on_hand"].notna().all()
    assert (
        shipped_by_batch["ship_qty"] <= shipped_by_batch["quantity_on_hand"]
    ).all()

    # The end-to-end baseline entry point must also write a valid plan.
    written_dispatch = run_naive_baseline(phase1_config)
    processed_dir = resolve_path(phase1_config["paths"]["processed_dir"])
    dispatch_path = processed_dir / "dispatch_plan.parquet"
    assert dispatch_path.is_file()
    assert list(pd.read_parquet(dispatch_path).columns) == DISPATCH_COLUMNS
    assert len(written_dispatch) == len(dispatch)

    kpis = evaluate_plan(
        dispatch_df=dispatch,
        demand_df=demand,
        warehouse_inv_df=data["warehouse_inventory"],
        transport_df=data["transport_matrix"],
        config=phase1_config,
        reference_date=reference_date,
    )
    assert set(KPI_KEYS).issubset(kpis)
    assert kpis["total_transport_cost"] >= 0
    assert kpis["total_shortage_units"] >= 0
    assert kpis["total_expiry_waste_units"] >= 0
    assert kpis["expired_in_transit_units"] >= 0
    assert 0.0 <= kpis["fill_rate_pct"] <= 100.0
    assert kpis["total_objective_cost"] >= 0


def test_evaluate_plan_counts_existing_store_stock(phase1_config: dict) -> None:
    reference_date = pd.Timestamp("2026-01-01")
    dispatch = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "batch_id": "B001-001-01",
                "store_id": "ST001",
                "sku_id": "SKU001",
                "ship_qty": 20,
            }
        ]
    )
    demand = pd.DataFrame(
        [{"store_id": "ST001", "sku_id": "SKU001", "demand_units": 100}]
    )
    store_inventory = pd.DataFrame(
        [
            {
                "store_id": "ST001",
                "sku_id": "SKU001",
                "current_stock": 80,
                "max_storage_capacity": 500,
            }
        ]
    )
    warehouse_inventory = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "sku_id": "SKU001",
                "batch_id": "B001-001-01",
                "quantity_on_hand": 50,
                "expiry_date": reference_date + pd.Timedelta(days=30),
            }
        ]
    )
    transport = pd.DataFrame(
        [
            {
                "warehouse_id": "WH001",
                "store_id": "ST001",
                "cost_per_unit": 2.0,
                "lead_time_days": 1,
                "route_capacity": 100,
            }
        ]
    )

    kpis = evaluate_plan(
        dispatch_df=dispatch,
        demand_df=demand,
        warehouse_inv_df=warehouse_inventory,
        transport_df=transport,
        config=phase1_config,
        store_inv_df=store_inventory,
        reference_date=reference_date,
    )

    # 80 units already in store + 20 shipped = 100 demand units fulfilled.
    assert kpis["total_shortage_units"] == 0
    assert kpis["fill_rate_pct"] == 100.0
