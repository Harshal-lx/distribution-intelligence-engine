"""Deterministic FEFO-constrained linear program for warehouse dispatch.

The optimizer chooses how many units of every warehouse batch to ship to every
store so that total transport, shortage and expiry-waste cost is minimized. Two
rules make the plan operationally safe:

* **Hard shelf-life block:** a shipment variable only exists when the batch
  survives the route's lead time plus the configured minimum sell window
  (``lead_time_days + min_sell_days <= days_to_expiry`` and
  ``days_to_expiry > 0``). Expired-in-transit shipments are therefore
  impossible by construction.
* **FEFO tie-breaker:** a tiny negative reward on ``1 / days_to_expiry`` makes
  the solver prefer the oldest feasible batch whenever all other costs tie.

Run directly with::

    python -m src.optimization.lp_optimizer
    # or
    python src/optimization/lp_optimizer.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pulp

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Support both ``python -m src.optimization.lp_optimizer`` and
# ``python src/optimization/lp_optimizer.py``.
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.baseline import (
    DEMAND_COLUMNS,
    DISPATCH_COLUMNS,
    KPI_KEYS,
    evaluate_plan,
    load_config,
    naive_allocate,
    resolve_path,
)

DEMAND_REQUIRED = ["store_id", "sku_id", "demand_units"]
WAREHOUSE_REQUIRED = [
    "warehouse_id",
    "sku_id",
    "batch_id",
    "quantity_on_hand",
    "expiry_date",
]
STORE_REQUIRED = ["store_id", "sku_id", "current_stock", "max_storage_capacity"]
TRANSPORT_REQUIRED = [
    "warehouse_id",
    "store_id",
    "cost_per_unit",
    "lead_time_days",
    "route_capacity",
]

# Numerical tolerance used to drop solver noise from the dispatch plan.
SHIP_QTY_TOLERANCE = 1e-6

# PuLP 4.x removed the bundled CBC binary and the ``PULP_CBC_CMD`` class.
# ``COIN_CMD`` invokes the same CBC solver through the ``pulp[cbc]`` extra.
CBC_SOLVER = getattr(pulp, "PULP_CBC_CMD", pulp.COIN_CMD)


def _require_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def build_demand_from_forecasts(forecasts_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the ``p50`` forecast over the planning horizon per store/SKU."""
    _require_columns(forecasts_df, ["store_id", "sku_id", "p50"], "forecasts_df")
    demand = (
        forecasts_df.groupby(["store_id", "sku_id"], as_index=False)["p50"]
        .sum()
        .rename(columns={"p50": "demand_units"})
    )
    demand["demand_units"] = demand["demand_units"].astype("float64")
    return demand[DEMAND_COLUMNS]


def _prepare_demand(
    demand_df: pd.DataFrame,
    store_inv_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach store stock and derive net demand plus storage headroom."""
    _require_columns(demand_df, DEMAND_REQUIRED, "demand_df")
    _require_columns(store_inv_df, STORE_REQUIRED, "store_inv_df")

    demand = (
        demand_df[DEMAND_REQUIRED]
        .groupby(["store_id", "sku_id"], as_index=False)["demand_units"]
        .sum()
    )
    demand["demand_units"] = demand["demand_units"].astype("float64")

    inventory = store_inv_df[STORE_REQUIRED].copy()
    inventory["current_stock"] = inventory["current_stock"].astype("float64")
    inventory["max_storage_capacity"] = inventory[
        "max_storage_capacity"
    ].astype("float64")

    demand = demand.merge(
        inventory, on=["store_id", "sku_id"], how="left", validate="many_to_one"
    )
    demand["current_stock"] = demand["current_stock"].fillna(0.0)
    demand["max_storage_capacity"] = demand["max_storage_capacity"].fillna(
        demand["current_stock"] + demand["demand_units"]
    )
    demand["net_demand"] = (
        demand["demand_units"] - demand["current_stock"]
    ).clip(lower=0.0)
    demand["store_headroom"] = (
        demand["max_storage_capacity"] - demand["current_stock"]
    ).clip(lower=0.0)
    return demand


def solve_fefo_lp(
    demand_df: pd.DataFrame,
    warehouse_inv_df: pd.DataFrame,
    store_inv_df: pd.DataFrame,
    transport_df: pd.DataFrame,
    config: dict[str, Any],
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Solve the FEFO-constrained dispatch LP and return a dispatch plan.

    Parameters
    ----------
    demand_df:
        One row per ``(store_id, sku_id)`` with the horizon demand in
        ``demand_units``.
    warehouse_inv_df:
        Warehouse batches with ``quantity_on_hand`` and ``expiry_date``.
    store_inv_df:
        Store positions with ``current_stock`` and ``max_storage_capacity``.
    transport_df:
        Lane attributes: ``cost_per_unit``, ``lead_time_days`` and
        ``route_capacity``.
    config:
        Parsed ``config.yaml``. All weights and horizons are read from
        ``config["optimization"]``.
    reference_date:
        Day the plan is executed. Shelf life is measured from this date. It
        defaults to today, matching :func:`evaluate_plan`.
    """
    _require_columns(warehouse_inv_df, WAREHOUSE_REQUIRED, "warehouse_inv_df")
    _require_columns(store_inv_df, STORE_REQUIRED, "store_inv_df")
    _require_columns(transport_df, TRANSPORT_REQUIRED, "transport_df")

    opt = config["optimization"]
    horizon_days = int(opt["planning_horizon_days"])
    min_sell_days = int(opt["min_sell_days"])
    shortage_alpha = float(opt["shortage_penalty_alpha"])
    expiry_beta = float(opt["expiry_penalty_beta"])
    fefo_epsilon = float(opt["fefo_epsilon"])

    ref_date = (
        pd.Timestamp(reference_date).normalize()
        if reference_date is not None
        else pd.Timestamp.today().normalize()
    )

    demand = _prepare_demand(demand_df, store_inv_df)

    # --- Inputs keyed for fast constraint construction --------------------
    net_demand = {
        (row.store_id, row.sku_id): float(row.net_demand)
        for row in demand.itertuples(index=False)
    }
    store_headroom = {
        (row.store_id, row.sku_id): float(row.store_headroom)
        for row in demand.itertuples(index=False)
    }
    stores_by_sku: dict[str, list[str]] = {
        str(sku_id): group["store_id"].tolist()
        for sku_id, group in demand.groupby("sku_id", sort=False)
    }

    transport = transport_df[TRANSPORT_REQUIRED].copy()
    transport["cost_per_unit"] = transport["cost_per_unit"].astype("float64")
    transport["lead_time_days"] = transport["lead_time_days"].astype("int64")
    transport["route_capacity"] = transport["route_capacity"].astype("float64")
    lane_cost = {
        (row.warehouse_id, row.store_id): float(row.cost_per_unit)
        for row in transport.itertuples(index=False)
    }
    lane_lead_time = {
        (row.warehouse_id, row.store_id): int(row.lead_time_days)
        for row in transport.itertuples(index=False)
    }
    lane_capacity = {
        (row.warehouse_id, row.store_id): float(row.route_capacity)
        for row in transport.itertuples(index=False)
    }

    batches = warehouse_inv_df[WAREHOUSE_REQUIRED].copy()
    batches["quantity_on_hand"] = batches["quantity_on_hand"].astype("float64")
    batches["expiry_date"] = pd.to_datetime(batches["expiry_date"]).dt.normalize()
    batches["days_to_expiry"] = (batches["expiry_date"] - ref_date).dt.days
    batches = batches.reset_index(drop=True)
    batch_quantity = {
        (row.warehouse_id, row.sku_id, row.batch_id): float(row.quantity_on_hand)
        for row in batches.itertuples(index=False)
    }

    # --- Model and decision variables -------------------------------------
    problem = pulp.LpProblem("fefo_dispatch", pulp.LpMinimize)

    shipments: dict[tuple[str, str, str, str], pulp.LpVariable] = {}
    shipment_days: dict[tuple[str, str, str, str], int] = {}
    shipment_cost: dict[tuple[str, str, str, str], float] = {}
    variable_index = 0

    for batch in batches.itertuples(index=False):
        warehouse_id = batch.warehouse_id
        sku_id = batch.sku_id
        batch_id = batch.batch_id
        days_to_expiry = int(batch.days_to_expiry)

        # A batch can only travel if it is still sellable on arrival.
        if days_to_expiry <= 0:
            continue

        for store_id in stores_by_sku.get(sku_id, []):
            lane = (warehouse_id, store_id)
            if lane not in lane_lead_time:
                continue
            if lane_lead_time[lane] + min_sell_days > days_to_expiry:
                continue

            key = (warehouse_id, store_id, sku_id, batch_id)
            shipments[key] = problem.add_variable(
                f"x_{variable_index}", lowBound=0, cat="Continuous"
            )
            shipment_days[key] = days_to_expiry
            shipment_cost[key] = lane_cost[lane]
            variable_index += 1

    shortages: dict[tuple[str, str], pulp.LpVariable] = {}
    for index, (store_id, sku_id) in enumerate(net_demand):
        shortages[(store_id, sku_id)] = problem.add_variable(
            f"u_{index}", lowBound=0, cat="Continuous"
        )

    waste: dict[tuple[str, str, str], pulp.LpVariable] = {}
    waste_index = 0
    for batch in batches.itertuples(index=False):
        if int(batch.days_to_expiry) > horizon_days:
            continue
        key = (batch.warehouse_id, batch.sku_id, batch.batch_id)
        waste[key] = problem.add_variable(
            f"e_{waste_index}", lowBound=0, cat="Continuous"
        )
        waste_index += 1

    # --- Objective ---------------------------------------------------------
    transport_cost = pulp.lpSum(
        shipment_cost[key] * variable for key, variable in shipments.items()
    )
    shortage_cost = shortage_alpha * pulp.lpSum(shortages.values())
    waste_cost = expiry_beta * pulp.lpSum(waste.values())
    fefo_tie_breaker = -fefo_epsilon * pulp.lpSum(
        (1.0 / max(1, shipment_days[key])) * variable
        for key, variable in shipments.items()
    )
    problem += (
        transport_cost + shortage_cost + waste_cost + fefo_tie_breaker
    )

    # --- Constraints -------------------------------------------------------
    # 1. Warehouse batch supply.
    shipments_by_batch: dict[tuple[str, str, str], list[pulp.LpVariable]] = {}
    for key, variable in shipments.items():
        warehouse_id, _store_id, sku_id, batch_id = key
        shipments_by_batch.setdefault(
            (warehouse_id, sku_id, batch_id), []
        ).append(variable)

    for batch in batches.itertuples(index=False):
        batch_key = (batch.warehouse_id, batch.sku_id, batch.batch_id)
        variables = shipments_by_batch.get(batch_key, [])
        if not variables:
            continue
        problem += (
            pulp.lpSum(variables) <= batch_quantity[batch_key],
            f"supply_{batch.warehouse_id}_{batch.sku_id}_{batch.batch_id}",
        )

    # 2. Store demand balance and 3. store storage capacity.
    shipments_by_store: dict[tuple[str, str], list[pulp.LpVariable]] = {}
    for key, variable in shipments.items():
        _warehouse_id, store_id, sku_id, _batch_id = key
        shipments_by_store.setdefault((store_id, sku_id), []).append(variable)

    for (store_id, sku_id), need in net_demand.items():
        variables = shipments_by_store.get((store_id, sku_id), [])
        problem += (
            pulp.lpSum(variables) + shortages[(store_id, sku_id)] == need,
            f"balance_{store_id}_{sku_id}",
        )
        problem += (
            pulp.lpSum(variables) <= store_headroom[(store_id, sku_id)],
            f"store_capacity_{store_id}_{sku_id}",
        )

    # 4. Route capacity.
    shipments_by_lane: dict[tuple[str, str], list[pulp.LpVariable]] = {}
    for key, variable in shipments.items():
        warehouse_id, store_id, _sku_id, _batch_id = key
        shipments_by_lane.setdefault((warehouse_id, store_id), []).append(variable)

    for lane, variables in shipments_by_lane.items():
        problem += (
            pulp.lpSum(variables) <= lane_capacity[lane],
            f"route_capacity_{lane[0]}_{lane[1]}",
        )

    # 5. Expiry waste accounting for batches expiring inside the horizon.
    for (warehouse_id, sku_id, batch_id), variable in waste.items():
        batch_key = (warehouse_id, sku_id, batch_id)
        shipped = pulp.lpSum(shipments_by_batch.get(batch_key, []))
        problem += (
            variable == batch_quantity[batch_key] - shipped,
            f"waste_{warehouse_id}_{sku_id}_{batch_id}",
        )

    # --- Solve -------------------------------------------------------------
    stats = problem.solve(CBC_SOLVER(msg=False))
    status = getattr(stats, "status_str", None)
    if status is None:  # PuLP 3.x fallback
        status = pulp.LpStatus[problem.status]
    assert status == "Optimal", f"FEFO LP did not solve to optimality: {status}"

    rows = [
        {
            "warehouse_id": key[0],
            "batch_id": key[3],
            "store_id": key[1],
            "sku_id": key[2],
            "ship_qty": float(variable.value() or 0.0),
        }
        for key, variable in shipments.items()
        if float(variable.value() or 0.0) > SHIP_QTY_TOLERANCE
    ]

    if not rows:
        return pd.DataFrame(
            {
                "warehouse_id": pd.Series(dtype="object"),
                "batch_id": pd.Series(dtype="object"),
                "store_id": pd.Series(dtype="object"),
                "sku_id": pd.Series(dtype="object"),
                "ship_qty": pd.Series(dtype="float64"),
            }
        )

    dispatch = pd.DataFrame(rows, columns=DISPATCH_COLUMNS)
    dispatch["ship_qty"] = dispatch["ship_qty"].astype("float64")
    dispatch = dispatch.sort_values(
        ["warehouse_id", "batch_id", "store_id", "sku_id"]
    ).reset_index(drop=True)
    return dispatch


def _format_kpi_table(
    lp_kpis: dict[str, float | int],
    baseline_kpis: dict[str, float | int],
) -> str:
    """Render the six KPIs side by side with an LP-minus-baseline delta."""
    labels = {
        "total_transport_cost": "Transport cost",
        "total_shortage_units": "Shortage units",
        "total_expiry_waste_units": "Expiry waste units",
        "expired_in_transit_units": "Expired in transit units",
        "fill_rate_pct": "Fill rate (%)",
        "total_objective_cost": "Total objective cost",
    }
    header = (
        f"{'KPI':<28}{'FEFO LP':>16}{'Naive Baseline':>18}{'Delta':>16}"
    )
    lines = [header, "-" * len(header)]
    for key in KPI_KEYS:
        lp_value = float(lp_kpis[key])
        baseline_value = float(baseline_kpis[key])
        lines.append(
            f"{labels[key]:<28}{lp_value:>16,.2f}"
            f"{baseline_value:>18,.2f}{lp_value - baseline_value:>16,.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    config = load_config()

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    outputs_dir = resolve_path(config["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    forecasts = pd.read_parquet(processed_dir / "forecasts.parquet")
    warehouse_inventory = pd.read_parquet(raw_dir / "warehouse_inventory.parquet")
    store_inventory = pd.read_parquet(raw_dir / "store_inventory.parquet")
    transport = pd.read_parquet(raw_dir / "transport_matrix.parquet")

    demand = build_demand_from_forecasts(forecasts)

    # Inventory is evaluated on the day before the forecast window starts.
    reference_date = pd.to_datetime(forecasts["date"]).min() - pd.Timedelta(days=1)

    lp_plan = solve_fefo_lp(
        demand_df=demand,
        warehouse_inv_df=warehouse_inventory,
        store_inv_df=store_inventory,
        transport_df=transport,
        config=config,
        reference_date=reference_date,
    )
    baseline_plan = naive_allocate(
        warehouse_inv_df=warehouse_inventory,
        demand_df=demand,
        store_inv_df=store_inventory,
        config=config,
    )

    lp_kpis = evaluate_plan(
        lp_plan,
        demand,
        warehouse_inventory,
        transport,
        config,
        store_inv_df=store_inventory,
        reference_date=reference_date,
    )
    baseline_kpis = evaluate_plan(
        baseline_plan,
        demand,
        warehouse_inventory,
        transport,
        config,
        store_inv_df=store_inventory,
        reference_date=reference_date,
    )

    output_path = outputs_dir / "dispatch_plan_lp.parquet"
    lp_plan.to_parquet(output_path, index=False)

    print(f"FEFO LP dispatch plan written to {output_path}")
    print(f"  rows: {len(lp_plan):,} | shipped units: {lp_plan['ship_qty'].sum():,.2f}")
    print()
    print(_format_kpi_table(lp_kpis, baseline_kpis))


if __name__ == "__main__":
    main()
