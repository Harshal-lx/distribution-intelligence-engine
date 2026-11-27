"""Inventory risk detection for stores and warehouse batches.

The engine joins the demand forecast with current store stock and the transport
network to flag stockout risk, and inspects warehouse batches to flag stock that
will expire inside the planning horizon.

Run directly with::

    python -m src.optimization.risk_engine
    # or
    python src/optimization/risk_engine.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

GROUP_KEYS = ["store_id", "sku_id"]

STORE_RISK_COLUMNS = [
    "store_id",
    "sku_id",
    "current_stock",
    "avg_daily_demand",
    "days_of_cover",
    "min_lead_time",
    "stockout_risk",
]
WAREHOUSE_RISK_COLUMNS = [
    "warehouse_id",
    "sku_id",
    "batch_id",
    "quantity_on_hand",
    "expiry_date",
    "days_to_expiry",
    "expiry_risk",
]

# Used when a series has no forecasted demand: stock effectively never runs out.
INFINITE_DAYS_OF_COVER = 999.0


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


def compute_store_risk(
    forecasts_df: pd.DataFrame,
    store_inventory_df: pd.DataFrame,
    transport_df: pd.DataFrame,
) -> pd.DataFrame:
    """Flag store/SKU pairs whose cover is shorter than their lead time.

    ``avg_daily_demand`` is the mean ``p50`` over the forecast window.
    ``min_lead_time`` is the fastest inbound route to the store. A pair is at
    stockout risk when ``days_of_cover < min_lead_time``.
    """
    _require_columns(forecasts_df, ["date", *GROUP_KEYS, "p50"], "forecasts_df")
    _require_columns(
        store_inventory_df, [*GROUP_KEYS, "current_stock"], "store_inventory_df"
    )
    _require_columns(
        transport_df, ["store_id", "lead_time_days"], "transport_df"
    )

    demand = (
        forecasts_df.groupby(GROUP_KEYS, as_index=False)["p50"]
        .mean()
        .rename(columns={"p50": "avg_daily_demand"})
    )
    inventory = store_inventory_df[[*GROUP_KEYS, "current_stock"]].copy()

    risk = demand.merge(inventory, on=GROUP_KEYS, how="outer")
    risk["current_stock"] = risk["current_stock"].fillna(0.0).astype("float64")
    risk["avg_daily_demand"] = risk["avg_daily_demand"].fillna(0.0).astype("float64")

    positive_demand = risk["avg_daily_demand"].where(risk["avg_daily_demand"] > 0)
    risk["days_of_cover"] = (risk["current_stock"] / positive_demand).fillna(
        INFINITE_DAYS_OF_COVER
    )

    lead_times = (
        transport_df.groupby("store_id", as_index=False)["lead_time_days"]
        .min()
        .rename(columns={"lead_time_days": "min_lead_time"})
    )
    risk = risk.merge(lead_times, on="store_id", how="left")

    # A store without any known inbound route is treated as the worst case.
    fallback_lead_time = (
        int(transport_df["lead_time_days"].max()) if not transport_df.empty else 0
    )
    risk["min_lead_time"] = (
        risk["min_lead_time"].fillna(fallback_lead_time).astype("int64")
    )

    risk["stockout_risk"] = risk["days_of_cover"] < risk["min_lead_time"]
    risk = risk.sort_values(GROUP_KEYS).reset_index(drop=True)
    return risk[STORE_RISK_COLUMNS]


def compute_warehouse_expiry_risk(
    warehouse_inventory_df: pd.DataFrame,
    planning_horizon_days: int,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Flag warehouse batches expiring within the planning horizon."""
    _require_columns(
        warehouse_inventory_df,
        ["warehouse_id", "sku_id", "batch_id", "quantity_on_hand", "expiry_date"],
        "warehouse_inventory_df",
    )

    horizon = int(planning_horizon_days)
    if horizon < 0:
        raise ValueError("planning_horizon_days must be non-negative")

    batches = warehouse_inventory_df.copy()
    batches["expiry_date"] = pd.to_datetime(batches["expiry_date"]).dt.normalize()
    reference = (
        pd.Timestamp(reference_date).normalize()
        if reference_date is not None
        else pd.Timestamp.today().normalize()
    )

    batches["days_to_expiry"] = (batches["expiry_date"] - reference).dt.days
    batches["expiry_risk"] = batches["days_to_expiry"] <= horizon
    batches = batches.sort_values(["warehouse_id", "sku_id", "batch_id"])
    batches = batches.reset_index(drop=True)
    return batches[WAREHOUSE_RISK_COLUMNS]


def run_risk_engine(
    config: dict[str, Any] | None = None,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    reference_date: str | pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Load all required inputs and return store and warehouse risk frames."""
    config = config if config is not None else load_config()
    source_dir = (
        Path(raw_dir) if raw_dir is not None else resolve_path(config["paths"]["raw_dir"])
    )
    processed = (
        Path(processed_dir)
        if processed_dir is not None
        else resolve_path(config["paths"]["processed_dir"])
    )

    forecasts = pd.read_parquet(processed / "forecasts.parquet")
    store_inventory = pd.read_parquet(source_dir / "store_inventory.parquet")
    warehouse_inventory = pd.read_parquet(source_dir / "warehouse_inventory.parquet")
    transport = pd.read_parquet(source_dir / "transport_matrix.parquet")

    if reference_date is None:
        # Inventory is evaluated on the day before the forecast window starts.
        reference_date = pd.to_datetime(forecasts["date"]).min() - pd.Timedelta(
            days=1
        )

    planning_horizon = int(config["optimization"]["planning_horizon_days"])

    return {
        "store_risk": compute_store_risk(
            forecasts_df=forecasts,
            store_inventory_df=store_inventory,
            transport_df=transport,
        ),
        "warehouse_risk": compute_warehouse_expiry_risk(
            warehouse_inventory_df=warehouse_inventory,
            planning_horizon_days=planning_horizon,
            reference_date=reference_date,
        ),
    }


def main() -> None:
    config = load_config()
    risk = run_risk_engine(config)

    store_risk = risk["store_risk"]
    warehouse_risk = risk["warehouse_risk"]

    outputs_dir = resolve_path(config["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    store_risk.to_parquet(outputs_dir / "store_risk.parquet", index=False)
    warehouse_risk.to_parquet(
        outputs_dir / "warehouse_expiry_risk.parquet", index=False
    )

    print(f"Store risk rows: {len(store_risk):,}")
    print(f"  at stockout risk: {int(store_risk['stockout_risk'].sum()):,}")
    print(f"Warehouse batch rows: {len(warehouse_risk):,}")
    print(f"  at expiry risk: {int(warehouse_risk['expiry_risk'].sum()):,}")
    print(f"Risk tables written to {outputs_dir}")


if __name__ == "__main__":
    main()
