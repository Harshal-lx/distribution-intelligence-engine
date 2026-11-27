"""What-if scenario simulator for the distribution network.

The scenario engine re-runs the two planners (FEFO LP and naive baseline) on a
modified copy of the network so an executive can ask "what if demand jumps
30%?", "what if a warehouse goes dark?" or "what if freight gets more
expensive?" without touching the source data.

Every override is applied to deep copies. The caller's raw data, forecasts and
config are never mutated, which keeps the dashboard idempotent across reruns.

Example
-------
>>> result = run_scenario(raw_data, forecasts, config, demand_multiplier=1.3)
>>> result["comparison_df"].head()
"""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd

from src.optimization.baseline import (
    evaluate_plan,
    naive_allocate,
)
from src.optimization.lp_optimizer import (
    build_demand_from_forecasts,
    solve_fefo_lp,
)

REQUIRED_RAW_KEYS = (
    "warehouse_inventory",
    "transport_matrix",
    "store_inventory",
)

# Executive ordering: the headline cost first, then service and waste drivers.
COMPARISON_KPI_ORDER = [
    "total_objective_cost",
    "fill_rate_pct",
    "total_expiry_waste_units",
    "expired_in_transit_units",
    "total_shortage_units",
    "total_transport_cost",
]

KPI_LABELS = {
    "total_objective_cost": "Total Objective Cost",
    "fill_rate_pct": "Fill Rate (%)",
    "total_expiry_waste_units": "Expiry Waste Units",
    "expired_in_transit_units": "Expired-in-Transit Units",
    "total_shortage_units": "Shortage Units",
    "total_transport_cost": "Transport Cost",
}

# Every KPI is "lower is better" except the fill rate.
HIGHER_IS_BETTER = {"fill_rate_pct"}


def _require_raw_keys(raw_data: dict[str, pd.DataFrame]) -> None:
    missing = [key for key in REQUIRED_RAW_KEYS if key not in raw_data]
    if missing:
        raise KeyError(
            "raw_data is missing required datasets: "
            f"{missing}. Expected keys: {list(REQUIRED_RAW_KEYS)}"
        )


def _reference_date(forecasts_df: pd.DataFrame) -> pd.Timestamp:
    """Inventory is evaluated the day before the forecast window starts."""
    if forecasts_df.empty:
        raise ValueError("forecasts_df is empty; cannot derive a reference date")
    first_forecast_day = pd.to_datetime(forecasts_df["date"]).min()
    return pd.Timestamp(first_forecast_day).normalize() - pd.Timedelta(days=1)


def _apply_forecast_multiplier(
    forecasts_df: pd.DataFrame, demand_multiplier: float
) -> pd.DataFrame:
    """Scale every demand quantile on a copy of the forecast frame."""
    forecasts = forecasts_df.copy(deep=True)
    quantiles = [column for column in ("p10", "p50", "p90") if column in forecasts]
    if "p50" not in quantiles:
        raise ValueError("forecasts_df must contain a p50 column")
    for column in quantiles:
        forecasts[column] = (
            forecasts[column].astype("float64") * float(demand_multiplier)
        )
    return forecasts


def _apply_warehouse_outages(
    warehouse_inv_df: pd.DataFrame, disabled_warehouses: list[str]
) -> pd.DataFrame:
    """Simulate an outage by zeroing the stock of the selected warehouses."""
    inventory = warehouse_inv_df.copy(deep=True)
    if not disabled_warehouses:
        return inventory

    known_warehouses = set(inventory["warehouse_id"].astype(str).unique())
    unknown = sorted(set(disabled_warehouses) - known_warehouses)
    if unknown:
        raise ValueError(
            "disabled_warehouses contains unknown warehouse_id values: "
            f"{unknown}. Known warehouses: {sorted(known_warehouses)}"
        )

    outage_mask = inventory["warehouse_id"].astype(str).isin(disabled_warehouses)
    inventory.loc[outage_mask, "quantity_on_hand"] = 0
    return inventory


def _apply_transport_multiplier(
    transport_df: pd.DataFrame, transport_cost_multiplier: float
) -> pd.DataFrame:
    transport = transport_df.copy(deep=True)
    transport["cost_per_unit"] = (
        transport["cost_per_unit"].astype("float64") * transport_cost_multiplier
    )
    return transport


def cost_breakdown(
    kpis: dict[str, float | int], config: dict[str, Any]
) -> dict[str, float]:
    """Split the objective cost into transport, shortage and waste penalty."""
    optimization = config["optimization"]
    alpha = float(optimization["shortage_penalty_alpha"])
    beta = float(optimization["expiry_penalty_beta"])
    return {
        "Transport": float(kpis["total_transport_cost"]),
        "Shortage Penalty": alpha * float(kpis["total_shortage_units"]),
        "Waste Penalty": beta * float(kpis["total_expiry_waste_units"]),
    }


def build_comparison(
    lp_kpis: dict[str, float | int],
    baseline_kpis: dict[str, float | int],
) -> pd.DataFrame:
    """Build a one-row-per-KPI comparison of the two plans.

    Columns: ``kpi``, ``label``, ``fefo_lp``, ``naive_baseline``, ``delta``
    (LP minus baseline), ``delta_pct`` and ``preferred`` (which plan wins).
    """
    rows: list[dict[str, Any]] = []
    for key in COMPARISON_KPI_ORDER:
        lp_value = float(lp_kpis[key])
        baseline_value = float(baseline_kpis[key])
        delta = lp_value - baseline_value
        delta_pct = (
            float("nan") if baseline_value == 0 else 100.0 * delta / abs(baseline_value)
        )

        if abs(delta) < 1e-9:
            preferred = "Tie"
        elif (delta < 0) != (key in HIGHER_IS_BETTER):
            preferred = "FEFO LP"
        else:
            preferred = "Naive Baseline"

        rows.append(
            {
                "kpi": key,
                "label": KPI_LABELS[key],
                "fefo_lp": lp_value,
                "naive_baseline": baseline_value,
                "delta": delta,
                "delta_pct": delta_pct,
                "preferred": preferred,
            }
        )
    return pd.DataFrame(rows)


def run_scenario(
    raw_data: dict[str, pd.DataFrame],
    forecasts_df: pd.DataFrame,
    config: dict[str, Any],
    demand_multiplier: float = 1.0,
    disabled_warehouses: list[str] | None = None,
    transport_cost_multiplier: float = 1.0,
    shortage_penalty_alpha: float | None = None,
    expiry_penalty_beta: float | None = None,
) -> dict[str, Any]:
    """Re-run the FEFO LP and the naive baseline under a scenario.

    Parameters
    ----------
    raw_data:
        Loaded raw frames keyed by dataset name. Must include
        ``warehouse_inventory``, ``transport_matrix`` and ``store_inventory``.
    forecasts_df:
        The ``forecasts.parquet`` contract frame (``date``, ``store_id``,
        ``sku_id``, ``p10``, ``p50``, ``p90``).
    config:
        Parsed ``config.yaml``. Deep-copied before overrides are applied.
    demand_multiplier:
        Multiplies every forecast quantile (``1.3`` = a +30% demand spike).
    disabled_warehouses:
        Warehouse IDs forced to zero stock to simulate an outage.
    transport_cost_multiplier:
        Scales every lane's ``cost_per_unit`` (``1.2`` = +20% freight).
    shortage_penalty_alpha:
        Optional override of ``optimization.shortage_penalty_alpha``.
    expiry_penalty_beta:
        Optional override of ``optimization.expiry_penalty_beta``.

    Returns
    -------
    dict
        ``lp_dispatch``, ``baseline_dispatch``, ``lp_kpis``, ``baseline_kpis``
        and ``comparison_df``, plus context used by the dashboard
        (``demand_df``, ``forecasts``, ``config``, ``reference_date``,
        ``overrides``).
    """
    _require_raw_keys(raw_data)
    if demand_multiplier <= 0:
        raise ValueError("demand_multiplier must be greater than zero")
    if transport_cost_multiplier < 0:
        raise ValueError("transport_cost_multiplier cannot be negative")
    if shortage_penalty_alpha is not None and shortage_penalty_alpha < 0:
        raise ValueError("shortage_penalty_alpha cannot be negative")
    if expiry_penalty_beta is not None and expiry_penalty_beta < 0:
        raise ValueError("expiry_penalty_beta cannot be negative")

    disabled = sorted(set(disabled_warehouses or []))

    # --- 1. Apply overrides to copies -------------------------------------
    scenario_config = copy.deepcopy(config)
    optimization = scenario_config["optimization"]
    if shortage_penalty_alpha is not None:
        optimization["shortage_penalty_alpha"] = float(shortage_penalty_alpha)
    if expiry_penalty_beta is not None:
        optimization["expiry_penalty_beta"] = float(expiry_penalty_beta)

    forecasts = _apply_forecast_multiplier(forecasts_df, demand_multiplier)
    warehouse_inventory = _apply_warehouse_outages(
        raw_data["warehouse_inventory"], disabled
    )
    transport = _apply_transport_multiplier(
        raw_data["transport_matrix"], transport_cost_multiplier
    )
    store_inventory = raw_data["store_inventory"].copy(deep=True)

    demand = build_demand_from_forecasts(forecasts)
    reference_date = _reference_date(forecasts)

    # --- 2. Plan with both allocators -------------------------------------
    lp_dispatch = solve_fefo_lp(
        demand_df=demand,
        warehouse_inv_df=warehouse_inventory,
        store_inv_df=store_inventory,
        transport_df=transport,
        config=scenario_config,
        reference_date=reference_date,
    )
    baseline_dispatch = naive_allocate(
        warehouse_inv_df=warehouse_inventory,
        demand_df=demand,
        store_inv_df=store_inventory,
        config=scenario_config,
    )

    # --- 3. Score both plans on the same scenario -------------------------
    lp_kpis = evaluate_plan(
        lp_dispatch,
        demand,
        warehouse_inventory,
        transport,
        scenario_config,
        store_inv_df=store_inventory,
        reference_date=reference_date,
    )
    baseline_kpis = evaluate_plan(
        baseline_dispatch,
        demand,
        warehouse_inventory,
        transport,
        scenario_config,
        store_inv_df=store_inventory,
        reference_date=reference_date,
    )

    return {
        "lp_dispatch": lp_dispatch,
        "baseline_dispatch": baseline_dispatch,
        "lp_kpis": lp_kpis,
        "baseline_kpis": baseline_kpis,
        "comparison_df": build_comparison(lp_kpis, baseline_kpis),
        "demand_df": demand,
        "forecasts": forecasts,
        "config": scenario_config,
        "reference_date": reference_date,
        "overrides": {
            "demand_multiplier": float(demand_multiplier),
            "disabled_warehouses": disabled,
            "transport_cost_multiplier": float(transport_cost_multiplier),
            "shortage_penalty_alpha": float(
                optimization["shortage_penalty_alpha"]
            ),
            "expiry_penalty_beta": float(optimization["expiry_penalty_beta"]),
        },
    }
