"""Synthetic FMCG data generator for the distribution intelligence engine.

Generates reproducible raw datasets that satisfy the project's strict parquet
data contracts. All volumes and pattern strengths are driven by ``config.yaml``.

Run directly with::

    python -m src.data_pipeline.generator
    # or
    python src/data_pipeline/generator.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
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
WAREHOUSE_COLUMNS = [
    "warehouse_id",
    "sku_id",
    "batch_id",
    "quantity_on_hand",
    "expiry_date",
]
TRANSPORT_COLUMNS = [
    "warehouse_id",
    "store_id",
    "cost_per_unit",
    "lead_time_days",
    "route_capacity",
]
STORE_INVENTORY_COLUMNS = [
    "store_id",
    "sku_id",
    "current_stock",
    "max_storage_capacity",
]

_EXPIRY_BUCKETS = ("near", "medium", "fresh")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the project YAML configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else base / path


def _sim(config: dict[str, Any]) -> dict[str, Any]:
    return config["simulation"]


def _gen(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("generator", {})


def _seed(config: dict[str, Any], offset: int = 0) -> int:
    return int(_sim(config)["random_seed"]) + offset


def _id_list(prefix: str, count: int) -> list[str]:
    width = max(3, len(str(count)))
    return [f"{prefix}{idx:0{width}d}" for idx in range(1, count + 1)]


def _last_date(last_date: str | pd.Timestamp | None = None) -> pd.Timestamp:
    if last_date is None:
        return pd.Timestamp.today().normalize()
    return pd.Timestamp(last_date).normalize()


def generate_sales_history(
    config: dict[str, Any],
    last_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate daily store/SKU sales with weekend, promo and noise effects."""
    sim = _sim(config)
    gen = _gen(config)
    rng = np.random.default_rng(_seed(config, 0))

    n_days = int(sim["history_days"])
    stores = _id_list("ST", int(sim["num_stores"]))
    skus = _id_list("SKU", int(sim["num_skus"]))
    end_date = _last_date(last_date)
    dates = pd.date_range(end=end_date, periods=n_days, freq="D")

    base_demand = rng.integers(
        int(gen.get("base_demand_min", 25)),
        int(gen.get("base_demand_max", 110)) + 1,
        size=len(skus),
    )
    store_multiplier = rng.uniform(
        float(gen.get("store_demand_multiplier_min", 0.60)),
        float(gen.get("store_demand_multiplier_max", 1.40)),
        size=len(stores),
    )
    base_price = np.round(
        rng.uniform(
            float(gen.get("price_min", 1.50)),
            float(gen.get("price_max", 25.00)),
            size=len(skus),
        ),
        2,
    )
    sku_to_base = dict(zip(skus, base_demand, strict=True))
    sku_to_price = dict(zip(skus, base_price, strict=True))
    store_to_multiplier = dict(zip(stores, store_multiplier, strict=True))

    frame = pd.MultiIndex.from_product(
        [dates, stores, skus], names=["date", "store_id", "sku_id"]
    ).to_frame(index=False)

    frame["base_demand"] = frame["sku_id"].map(sku_to_base).astype(float)
    frame["store_multiplier"] = frame["store_id"].map(store_to_multiplier).astype(float)
    frame["is_weekend"] = frame["date"].dt.day_of_week >= 5

    expected = frame["base_demand"] * frame["store_multiplier"]
    expected *= np.where(frame["is_weekend"], 1.0 + float(gen.get("weekend_lift", 0.25)), 1.0)

    promo_probability = float(gen.get("promo_probability", 0.12))
    promo_flag = rng.random(len(frame)) < promo_probability
    expected *= np.where(promo_flag, 1.0 + float(gen.get("promo_lift", 0.40)), 1.0)

    noise_cv = float(gen.get("demand_noise_cv", 0.18))
    noise = rng.normal(loc=1.0, scale=noise_cv, size=len(frame))
    noisy_demand = np.clip(expected.to_numpy() * noise, a_min=0.0, a_max=None)
    units_sold = np.rint(noisy_demand).astype("int64")

    price_jitter = float(gen.get("price_jitter", 0.05))
    price_noise = rng.normal(loc=1.0, scale=price_jitter, size=len(frame))
    unit_price = frame["sku_id"].map(sku_to_price).to_numpy(dtype=float) * price_noise
    unit_price = np.round(np.clip(unit_price, a_min=0.01, a_max=None), 2)

    result = pd.DataFrame(
        {
            "date": frame["date"].to_numpy(),
            "store_id": frame["store_id"].to_numpy(),
            "sku_id": frame["sku_id"].to_numpy(),
            "units_sold": units_sold,
            "unit_price": unit_price,
            "promo_flag": promo_flag.astype("int8"),
        },
        columns=SALES_COLUMNS,
    )
    return result


def generate_warehouse_inventory(
    config: dict[str, Any],
    last_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate 2-3 staggered-expiry batches per warehouse/SKU."""
    sim = _sim(config)
    gen = _gen(config)
    rng = np.random.default_rng(_seed(config, 1))

    warehouses = _id_list("WH", int(sim["num_warehouses"]))
    skus = _id_list("SKU", int(sim["num_skus"]))
    reference_date = _last_date(last_date)

    min_batches = int(gen.get("batches_per_sku_min", 2))
    max_batches = int(gen.get("batches_per_sku_max", 3))
    qty_min = int(gen.get("batch_quantity_min", 80))
    qty_max = int(gen.get("batch_quantity_max", 450))

    expiry_ranges = {
        "near": (
            int(gen.get("near_expiry_days_min", 3)),
            int(gen.get("near_expiry_days_max", 6)),
        ),
        "medium": (
            int(gen.get("medium_expiry_days_min", 10)),
            int(gen.get("medium_expiry_days_max", 25)),
        ),
        "fresh": (
            int(gen.get("fresh_expiry_days_min", 30)),
            int(gen.get("fresh_expiry_days_max", 60)),
        ),
    }

    rows: list[dict[str, Any]] = []
    for warehouse_id in warehouses:
        warehouse_number = int(warehouse_id.removeprefix("WH"))
        for sku_id in skus:
            sku_number = int(sku_id.removeprefix("SKU"))
            n_batches = int(rng.integers(min_batches, max_batches + 1))
            buckets = rng.choice(_EXPIRY_BUCKETS, size=n_batches, replace=False)

            batch_days = []
            for bucket in buckets:
                low, high = expiry_ranges[str(bucket)]
                batch_days.append(int(rng.integers(low, high + 1)))
            batch_days.sort()

            for batch_index, days_left in enumerate(batch_days, start=1):
                rows.append(
                    {
                        "warehouse_id": warehouse_id,
                        "sku_id": sku_id,
                        "batch_id": f"B{warehouse_number:03d}-{sku_number:03d}-{batch_index:02d}",
                        "quantity_on_hand": int(rng.integers(qty_min, qty_max + 1)),
                        "expiry_date": reference_date + pd.Timedelta(days=days_left),
                    }
                )

    return pd.DataFrame(rows, columns=WAREHOUSE_COLUMNS)


def generate_transport_matrix(config: dict[str, Any]) -> pd.DataFrame:
    """Generate a fully connected warehouse-store transport network."""
    sim = _sim(config)
    gen = _gen(config)
    rng = np.random.default_rng(_seed(config, 2))

    warehouses = _id_list("WH", int(sim["num_warehouses"]))
    stores = _id_list("ST", int(sim["num_stores"]))

    rows: list[dict[str, Any]] = []
    for warehouse_id in warehouses:
        for store_id in stores:
            rows.append(
                {
                    "warehouse_id": warehouse_id,
                    "store_id": store_id,
                    "cost_per_unit": round(
                        float(
                            rng.uniform(
                                float(gen.get("transport_cost_min", 2.0)),
                                float(gen.get("transport_cost_max", 15.0)),
                            )
                        ),
                        2,
                    ),
                    "lead_time_days": int(
                        rng.integers(
                            int(gen.get("lead_time_min", 1)),
                            int(gen.get("lead_time_max", 4)) + 1,
                        )
                    ),
                    "route_capacity": int(
                        rng.integers(
                            int(gen.get("route_capacity_min", 400)),
                            int(gen.get("route_capacity_max", 1200)) + 1,
                        )
                    ),
                }
            )

    return pd.DataFrame(rows, columns=TRANSPORT_COLUMNS)


def generate_store_inventory(config: dict[str, Any]) -> pd.DataFrame:
    """Generate a mix of low-stock and healthy-stock store/SKU positions."""
    sim = _sim(config)
    gen = _gen(config)
    rng = np.random.default_rng(_seed(config, 3))

    stores = _id_list("ST", int(sim["num_stores"]))
    skus = _id_list("SKU", int(sim["num_skus"]))

    low_stock_probability = float(gen.get("low_stock_probability", 0.40))
    low_stock_max = int(gen.get("low_stock_max", 25))
    healthy_min = int(gen.get("healthy_stock_min", 120))
    healthy_max = int(gen.get("healthy_stock_max", 400))
    headroom_min = int(gen.get("storage_headroom_min", 100))
    headroom_max = int(gen.get("storage_headroom_max", 500))

    rows: list[dict[str, Any]] = []
    for store_id in stores:
        for sku_id in skus:
            if rng.random() < low_stock_probability:
                current_stock = int(rng.integers(0, low_stock_max + 1))
            else:
                current_stock = int(rng.integers(healthy_min, healthy_max + 1))

            max_storage_capacity = current_stock + int(
                rng.integers(headroom_min, headroom_max + 1)
            )
            rows.append(
                {
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "current_stock": current_stock,
                    "max_storage_capacity": max_storage_capacity,
                }
            )

    return pd.DataFrame(rows, columns=STORE_INVENTORY_COLUMNS)


def generate_all(
    config: dict[str, Any] | None = None,
    raw_dir: str | Path | None = None,
    last_date: str | pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate and write all four raw parquet datasets.

    Returns the generated frames keyed by file stem.
    """
    config = config if config is not None else load_config()
    output_dir = (
        Path(raw_dir)
        if raw_dir is not None
        else resolve_path(config["paths"]["raw_dir"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    end_date = _last_date(last_date)

    datasets = {
        "sales_history": generate_sales_history(config, last_date=end_date),
        "warehouse_inventory": generate_warehouse_inventory(config, last_date=end_date),
        "transport_matrix": generate_transport_matrix(config),
        "store_inventory": generate_store_inventory(config),
    }

    for name, frame in datasets.items():
        frame.to_parquet(output_dir / f"{name}.parquet", index=False)

    return datasets


def main() -> None:
    config = load_config()
    datasets = generate_all(config)
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    print(f"Generated raw datasets in {raw_dir}:")
    for name, frame in datasets.items():
        print(f"  - {name}.parquet: {len(frame):,} rows")


if __name__ == "__main__":
    main()
