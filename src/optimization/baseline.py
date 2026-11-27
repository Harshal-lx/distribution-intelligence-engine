"""Naive equal-split baseline allocator and reusable KPI evaluator.

The baseline intentionally ignores expiry dates and transport costs. It is the
reference point that the Phase 2 LP optimizer must beat. The KPI evaluator is
solver-agnostic and will be reused for the LP dispatch plan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DISPATCH_COLUMNS = ["warehouse_id", "batch_id", "store_id", "sku_id", "ship_qty"]
DEMAND_COLUMNS = ["store_id", "sku_id", "demand_units"]

KPI_KEYS = [
    "total_transport_cost",
    "total_shortage_units",
    "total_expiry_waste_units",
    "expired_in_transit_units",
    "fill_rate_pct",
    "total_objective_cost",
]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else base / path


def load_raw_data(
    config: dict[str, Any],
    raw_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the four raw parquet inputs."""
    directory = (
        Path(raw_dir) if raw_dir is not None else resolve_path(config["paths"]["raw_dir"])
    )
    names = [
        "sales_history",
        "warehouse_inventory",
        "transport_matrix",
        "store_inventory",
    ]
    return {
        name: pd.read_parquet(directory / f"{name}.parquet") for name in names
    }


def build_demand_forecast(
    sales_df: pd.DataFrame,
    horizon_days: int,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build a 7-day (or ``horizon_days``) store/SKU demand estimate.

    Until the forecasting phase exists, the naive baseline uses the most recent
    ``horizon_days`` of observed sales as its demand estimate.
    """
    required = {"date", "store_id", "sku_id", "units_sold"}
    missing = required.difference(sales_df.columns)
    if missing:
        raise ValueError(f"sales_df is missing columns: {sorted(missing)}")

    sales = sales_df.copy()
    sales["date"] = pd.to_datetime(sales["date"]).dt.normalize()
    end_date = (
        pd.Timestamp(reference_date).normalize()
        if reference_date is not None
        else sales["date"].max()
    )
    start_date = end_date - pd.Timedelta(days=int(horizon_days) - 1)
    window = sales.loc[sales["date"].between(start_date, end_date)]

    demand = (
        window.groupby(["store_id", "sku_id"], as_index=False)["units_sold"]
        .sum()
        .rename(columns={"units_sold": "demand_units"})
    )
    demand["demand_units"] = demand["demand_units"].astype("int64")
    return demand[DEMAND_COLUMNS]


def _equal_split_integer(
    needs: dict[str, int],
    total_available: int,
) -> dict[str, int]:
    """Split ``total_available`` equally, capping each store at its need."""
    allocation = {key: 0 for key in needs}
    remaining = max(int(total_available), 0)
    active = [key for key, need in needs.items() if need > 0]

    while remaining > 0 and active:
        share = remaining // len(active)
        if share == 0:
            for key in list(active):
                if remaining <= 0:
                    break
                allocation[key] += 1
                remaining -= 1
                if allocation[key] >= needs[key]:
                    active.remove(key)
            continue

        progressed = False
        for key in list(active):
            if remaining <= 0:
                break
            room = needs[key] - allocation[key]
            take = min(share, room, remaining)
            if take > 0:
                allocation[key] += take
                remaining -= take
                progressed = True
            if allocation[key] >= needs[key]:
                active.remove(key)

        if not progressed:
            break

    return allocation


def naive_allocate(
    warehouse_inv_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    store_inv_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Allocate stock equally across stores, ignoring expiry and transport cost.

    Batches are consumed in ``batch_id`` order (arbitrary/FIFO-by-ID), not FEFO.
    """
    demand = demand_df.copy()
    missing = {"store_id", "sku_id", "demand_units"}.difference(demand.columns)
    if missing:
        raise ValueError(f"demand_df is missing columns: {sorted(missing)}")

    inventory = store_inv_df[
        ["store_id", "sku_id", "current_stock", "max_storage_capacity"]
    ].copy()
    demand = demand.merge(inventory, on=["store_id", "sku_id"], how="left")
    demand["current_stock"] = demand["current_stock"].fillna(0).astype("int64")
    demand["max_storage_capacity"] = demand["max_storage_capacity"].fillna(
        demand["current_stock"] + demand["demand_units"]
    )
    demand["max_storage_capacity"] = demand["max_storage_capacity"].astype("int64")

    headroom = (
        demand["max_storage_capacity"] - demand["current_stock"]
    ).clip(lower=0)
    demand["need"] = (demand["demand_units"] - demand["current_stock"]).clip(lower=0)
    demand["need"] = np.minimum(demand["need"], headroom).astype("int64")

    batches = warehouse_inv_df[
        ["warehouse_id", "sku_id", "batch_id", "quantity_on_hand"]
    ].copy()
    batches["quantity_on_hand"] = batches["quantity_on_hand"].astype("int64")
    batches = batches.sort_values(["sku_id", "batch_id"]).reset_index(drop=True)

    rows: list[dict[str, Any]] = []

    for sku_id, sku_batches in batches.groupby("sku_id", sort=True):
        sku_demand = demand.loc[
            (demand["sku_id"] == sku_id) & (demand["need"] > 0)
        ]
        if sku_demand.empty or sku_batches.empty:
            continue

        needs = dict(
            zip(
                sku_demand["store_id"].tolist(),
                sku_demand["need"].astype(int).tolist(),
                strict=True,
            )
        )
        total_available = int(sku_batches["quantity_on_hand"].sum())
        store_allocation = _equal_split_integer(needs, total_available)

        batch_remaining = dict(
            zip(
                sku_batches["batch_id"].tolist(),
                sku_batches["quantity_on_hand"].astype(int).tolist(),
                strict=True,
            )
        )
        batch_warehouse = dict(
            zip(
                sku_batches["batch_id"].tolist(),
                sku_batches["warehouse_id"].tolist(),
                strict=True,
            )
        )
        batch_order = sku_batches["batch_id"].tolist()

        for store_id, quantity in store_allocation.items():
            quantity_left = int(quantity)
            for batch_id in batch_order:
                if quantity_left <= 0:
                    break
                available = batch_remaining[batch_id]
                if available <= 0:
                    continue
                shipped = min(quantity_left, available)
                rows.append(
                    {
                        "warehouse_id": batch_warehouse[batch_id],
                        "batch_id": batch_id,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "ship_qty": int(shipped),
                    }
                )
                batch_remaining[batch_id] -= shipped
                quantity_left -= shipped

    if not rows:
        return pd.DataFrame(
            {
                "warehouse_id": pd.Series(dtype="object"),
                "batch_id": pd.Series(dtype="object"),
                "store_id": pd.Series(dtype="object"),
                "sku_id": pd.Series(dtype="object"),
                "ship_qty": pd.Series(dtype="int64"),
            }
        )

    dispatch = pd.DataFrame(rows, columns=DISPATCH_COLUMNS)
    dispatch["ship_qty"] = dispatch["ship_qty"].astype("int64")
    return dispatch


def run_naive_baseline(
    config: dict[str, Any] | None = None,
    raw_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load raw data, run the naive allocator, and write ``dispatch_plan``."""
    config = config if config is not None else load_config()
    data = load_raw_data(config, raw_dir=raw_dir)
    horizon = int(config["optimization"]["planning_horizon_days"])
    reference_date = pd.to_datetime(data["sales_history"]["date"]).max()

    demand = build_demand_forecast(
        data["sales_history"], horizon_days=horizon, reference_date=reference_date
    )
    dispatch = naive_allocate(
        warehouse_inv_df=data["warehouse_inventory"],
        demand_df=demand,
        store_inv_df=data["store_inventory"],
        config=config,
    )

    if output_path is None:
        output_dir = resolve_path(config["paths"]["processed_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "dispatch_plan.parquet"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    dispatch.to_parquet(output_path, index=False)
    return dispatch


def evaluate_plan(
    dispatch_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    warehouse_inv_df: pd.DataFrame,
    transport_df: pd.DataFrame,
    config: dict[str, Any],
    store_inv_df: pd.DataFrame | None = None,
    reference_date: str | pd.Timestamp | None = None,
) -> dict[str, float | int]:
    """Evaluate any dispatch plan against demand, inventory and transport.

    ``store_inv_df`` optionally supplies each store's existing stock so shortage
    and fill rate are measured against effective supply (stock + shipment).
    ``reference_date`` is the day the plan is executed. It defaults to today,
    and controls shelf-life and expiry-waste calculations. Shipments that expire
    in transit are excluded from effective supply: they cannot fulfil demand and
    are reported separately as ``expired_in_transit_units``.
    """
    missing = set(DISPATCH_COLUMNS).difference(dispatch_df.columns)
    if missing:
        raise ValueError(f"dispatch_df is missing columns: {sorted(missing)}")

    opt = config["optimization"]
    horizon_days = int(opt["planning_horizon_days"])
    min_sell_days = int(opt["min_sell_days"])
    shortage_alpha = float(opt["shortage_penalty_alpha"])
    expiry_beta = float(opt["expiry_penalty_beta"])

    ref_date = (
        pd.Timestamp(reference_date).normalize()
        if reference_date is not None
        else pd.Timestamp.today().normalize()
    )

    dispatch = dispatch_df[DISPATCH_COLUMNS].copy()
    dispatch["ship_qty"] = dispatch["ship_qty"].astype("float64")

    # --- Transport cost and lead time -------------------------------------
    transport = transport_df[
        ["warehouse_id", "store_id", "cost_per_unit", "lead_time_days"]
    ].copy()
    dispatch = dispatch.merge(
        transport, on=["warehouse_id", "store_id"], how="left", validate="many_to_one"
    )
    dispatch["cost_per_unit"] = dispatch["cost_per_unit"].fillna(0.0)
    dispatch["lead_time_days"] = dispatch["lead_time_days"].fillna(0).astype("int64")
    total_transport_cost = float(
        (dispatch["ship_qty"] * dispatch["cost_per_unit"]).sum()
    )

    # --- Expiry waste and expired-in-transit ------------------------------
    inventory = warehouse_inv_df[
        ["warehouse_id", "sku_id", "batch_id", "quantity_on_hand", "expiry_date"]
    ].copy()
    inventory["quantity_on_hand"] = inventory["quantity_on_hand"].astype("float64")
    inventory["expiry_date"] = pd.to_datetime(inventory["expiry_date"]).dt.normalize()

    shipped_by_batch = (
        dispatch.groupby(["warehouse_id", "batch_id", "sku_id"], as_index=False)[
            "ship_qty"
        ]
        .sum()
        .rename(columns={"ship_qty": "shipped_qty"})
    )
    inventory = inventory.merge(
        shipped_by_batch, on=["warehouse_id", "batch_id", "sku_id"], how="left"
    )
    inventory["shipped_qty"] = (
        inventory["shipped_qty"].fillna(0.0).astype("float64")
    )
    inventory["remaining_qty"] = (
        inventory["quantity_on_hand"] - inventory["shipped_qty"]
    ).clip(lower=0).astype("float64")
    inventory["days_to_expiry"] = (
        inventory["expiry_date"] - ref_date
    ).dt.days

    soon_expiring = inventory["days_to_expiry"] <= horizon_days
    total_expiry_waste_units = float(
        inventory.loc[soon_expiring, "remaining_qty"].sum()
    )

    dispatch_with_expiry = dispatch.merge(
        inventory[
            ["warehouse_id", "sku_id", "batch_id", "days_to_expiry"]
        ].drop_duplicates(["warehouse_id", "sku_id", "batch_id"]),
        on=["warehouse_id", "sku_id", "batch_id"],
        how="left",
    )
    expired_mask = (
        dispatch_with_expiry["lead_time_days"] + min_sell_days
        > dispatch_with_expiry["days_to_expiry"]
    )
    dispatch_with_expiry["expired_qty"] = dispatch_with_expiry["ship_qty"].where(
        expired_mask, 0.0
    )
    expired_in_transit_units = float(dispatch_with_expiry["expired_qty"].sum())

    # Units that expire on the truck cannot satisfy store demand, so they are
    # removed from effective supply below.
    expired_by_store_sku = (
        dispatch_with_expiry.groupby(["store_id", "sku_id"], as_index=False)[
            "expired_qty"
        ].sum()
    )

    # --- Shortage and fill rate -------------------------------------------
    demand = demand_df.copy()
    if "demand_units" not in demand.columns:
        for candidate in ("demand", "units_demand", "units_sold"):
            if candidate in demand.columns:
                demand = demand.rename(columns={candidate: "demand_units"})
                break
    if not {"store_id", "sku_id", "demand_units"}.issubset(demand.columns):
        raise ValueError(
            "demand_df must contain store_id, sku_id and demand_units"
        )

    demand_totals = (
        demand.groupby(["store_id", "sku_id"], as_index=False)["demand_units"]
        .sum()
        .astype({"demand_units": "float64"})
    )
    shipped_totals = (
        dispatch.groupby(["store_id", "sku_id"], as_index=False)["ship_qty"]
        .sum()
        .astype({"ship_qty": "float64"})
    )
    comparison = demand_totals.merge(
        shipped_totals, on=["store_id", "sku_id"], how="outer"
    ).fillna(0)
    comparison["demand_units"] = comparison["demand_units"].astype("float64")
    comparison["ship_qty"] = comparison["ship_qty"].astype("float64")

    if store_inv_df is not None:
        stock = store_inv_df[["store_id", "sku_id", "current_stock"]].copy()
        stock["current_stock"] = stock["current_stock"].astype("float64")
        comparison = comparison.merge(
            stock,
            on=["store_id", "sku_id"],
            how="left",
            validate="many_to_one",
        )

    comparison["current_stock"] = (
        comparison["current_stock"].fillna(0.0).astype("float64")
        if "current_stock" in comparison.columns
        else 0.0
    )
    comparison = comparison.merge(
        expired_by_store_sku, on=["store_id", "sku_id"], how="left"
    )
    comparison["expired_qty"] = comparison["expired_qty"].fillna(0.0).astype(
        "float64"
    )
    comparison["valid_ship_qty"] = (
        comparison["ship_qty"] - comparison["expired_qty"]
    ).clip(lower=0.0)
    comparison["effective_supply"] = (
        comparison["current_stock"] + comparison["valid_ship_qty"]
    )

    total_demand = float(comparison["demand_units"].sum())
    total_shortage_units = float(
        (comparison["demand_units"] - comparison["effective_supply"])
        .clip(lower=0)
        .sum()
    )
    fulfilled_units = float(
        np.minimum(comparison["demand_units"], comparison["effective_supply"]).sum()
    )
    fill_rate_pct = (
        100.0 * fulfilled_units / total_demand if total_demand > 0 else 100.0
    )

    total_objective_cost = float(
        total_transport_cost
        + shortage_alpha * total_shortage_units
        + expiry_beta * total_expiry_waste_units
    )

    return {
        "total_transport_cost": total_transport_cost,
        "total_shortage_units": total_shortage_units,
        "total_expiry_waste_units": total_expiry_waste_units,
        "expired_in_transit_units": expired_in_transit_units,
        "fill_rate_pct": float(fill_rate_pct),
        "total_objective_cost": total_objective_cost,
    }


def main() -> None:
    config = load_config()
    dispatch = run_naive_baseline(config)
    print(f"Naive dispatch plan written with {len(dispatch):,} rows")


if __name__ == "__main__":
    main()
