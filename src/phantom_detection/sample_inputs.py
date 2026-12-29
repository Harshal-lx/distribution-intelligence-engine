"""Schema-valid standalone sample inputs.

Generates the three upstream contracts when they are absent so the module can
run in complete isolation during development:

* ``data/raw/sku_catalog.parquet``    - subset of Module 1's catalogue
* ``data/raw/slotting_plan.parquet``  - Module 1 slotting plan (bin <-> SKU)
* ``data/raw/forecasts.parquet``      - Core Engine demand forecast (p10/p50/p90)

Everything is produced from ``random_seed`` so the sample is byte-reproducible.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import (
    build_paths,
    ensure_directory,
    setting,
)

BASE_PRODUCTS: tuple[str, ...] = (
    "Amul Taaza Toned Milk",
    "Britannia Good Day Biscuits",
    "Tata Salt",
    "Aashirvaad Atta",
    "Fortune Sunflower Oil",
    "Maggi 2-Minute Noodles",
    "Parle-G Glucose Biscuits",
    "Haldiram's Aloo Bhujia",
    "Colgate Strong Teeth Toothpaste",
    "Dettol Original Soap",
    "Surf Excel Easy Wash",
    "Vim Dishwash Bar",
    "Coca-Cola Soft Drink",
    "Bisleri Mineral Water",
    "Nescafe Classic Coffee",
    "Red Label Tea",
    "Kissan Mixed Fruit Jam",
    "Dabur Honey",
    "Mother Dairy Curd",
    "Patanjali Ghee",
)

PACK_SIZES: tuple[str, ...] = (
    "250 g",
    "500 g",
    "1 kg",
    "750 ml",
    "Pack of 2",
    "Pack of 4",
)


def _sku_names(count: int) -> list[str]:
    names = [f"{base} {size}" for size in PACK_SIZES for base in BASE_PRODUCTS]
    index = 0
    while len(names) < count:
        names.append(f"Assorted Grocery Item {index:03d}")
        index += 1
    return names[:count]


def build_sku_catalog(config: Mapping[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """``sku_id, product_name, unit_price`` (float64 rupees)."""
    det = config["phantom_detection"]
    n_skus = int(det["bins_per_store"])
    names = _sku_names(n_skus)
    prices = np.round(rng.uniform(float(det["unit_price_min"]), float(det["unit_price_max"]), n_skus), 2)
    return pd.DataFrame(
        {
            "sku_id": [f"SKU-{i + 1:05d}" for i in range(n_skus)],
            "product_name": names,
            "unit_price": prices.astype("float64"),
        }
    )


def build_slotting_plan(
    config: Mapping[str, Any], catalog: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """``store_id, bin_id, sku_id, max_unit_capacity, assigned_qty, neighbor_confusion_score``."""
    det = config["phantom_detection"]
    n_stores = int(det["n_stores"])
    bins_per_store = int(det["bins_per_store"])
    det = config["phantom_detection"]
    cap_min = int(det["max_unit_capacity_min"])
    cap_max = int(det["max_unit_capacity_max"])
    high_p = float(det["neighbor_high_risk_probability"])

    rows: list[pd.DataFrame] = []
    sku_ids = catalog["sku_id"].to_numpy()
    for s in range(n_stores):
        store_id = f"ST-{s + 1:02d}"
        caps = rng.integers(cap_min, cap_max + 1, bins_per_store).astype("int64")
        assigned = np.round(
            caps * rng.uniform(float(det["assigned_qty_min_ratio"]), float(det["assigned_qty_max_ratio"]), bins_per_store)
        ).astype("int64")
        base_scores = rng.beta(1.6, 6.0, bins_per_store)
        high_mask = rng.random(bins_per_store) < high_p
        high_scores = rng.uniform(
            float(det["neighbor_high_risk_min"]), float(det["neighbor_high_risk_max"]), bins_per_store
        )
        neighbor_scores = np.where(high_mask, high_scores, base_scores)
        rows.append(
            pd.DataFrame(
                {
                    "store_id": store_id,
                    "bin_id": [f"{store_id}-BIN-{b + 1:03d}" for b in range(bins_per_store)],
                    "sku_id": [sku_ids[b % len(sku_ids)] for b in range(bins_per_store)],
                    "max_unit_capacity": caps,
                    "assigned_qty": assigned,
                    "neighbor_confusion_score": np.round(neighbor_scores.astype("float64"), 4),
                }
            )
        )
    plan = pd.concat(rows, ignore_index=True)
    return plan[
        [
            "store_id",
            "bin_id",
            "sku_id",
            "max_unit_capacity",
            "assigned_qty",
            "neighbor_confusion_score",
        ]
    ]


def build_forecasts(
    config: Mapping[str, Any], slotting: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """``date, store_id, sku_id, p10, p50, p90`` daily demand forecasts."""
    det = config["phantom_detection"]
    n_days = int(det["simulation_days"])
    history = int(det["forecast_history_days"])
    forward = int(det["forecast_forward_days"])
    start = pd.Timestamp(det["start_date"])
    sigma = float(det["demand_noise_sigma"])
    slow_p = float(det["slow_mover_probability"])

    sku_ids = np.sort(slotting["sku_id"].unique())
    base_rate = rng.uniform(float(det["daily_demand_min"]), float(det["daily_demand_max"]), len(sku_ids))
    slow_mask = rng.random(len(sku_ids)) < slow_p
    slow_rate = rng.uniform(float(det["slow_mover_demand_min"]), float(det["slow_mover_demand_max"]), len(sku_ids))
    base_rate = np.where(slow_mask, slow_rate, base_rate)

    dates = pd.date_range(start - pd.Timedelta(days=history), periods=n_days + history + forward, freq="D")
    weekday_factor = np.array([1.05, 0.95, 0.92, 0.98, 1.15, 1.28, 1.18], dtype="float64")
    factors = weekday_factor[dates.dayofweek.to_numpy()]

    frames: list[pd.DataFrame] = []
    for store_id in sorted(slotting["store_id"].unique()):
        noise = rng.normal(1.0, sigma, size=(len(dates), len(sku_ids)))
        p50 = np.clip(base_rate[None, :] * factors[:, None] * noise, 0.02, None)
        for j, sku_id in enumerate(sku_ids):
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "p10": np.round(p50[:, j] * 0.65, 4),
                        "p50": np.round(p50[:, j], 4),
                        "p90": np.round(p50[:, j] * 1.45, 4),
                    }
                )
            )
    forecasts = pd.concat(frames, ignore_index=True)
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    return forecasts[["date", "store_id", "sku_id", "p10", "p50", "p90"]]


def ensure_sample_inputs(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create the standalone sample inputs when missing and return their paths."""
    paths = paths or build_paths(config)
    raw_dir = ensure_directory(paths["raw_dir"])
    targets = {
        "sku_catalog": raw_dir / "sku_catalog.parquet",
        "slotting_plan": raw_dir / "slotting_plan.parquet",
        "forecasts": raw_dir / "forecasts.parquet",
    }
    if not force and all(path.exists() for path in targets.values()):
        return targets

    seed = int(setting(config, "phantom_detection", "random_seed", default=42))
    rng = np.random.default_rng(seed)
    catalog = build_sku_catalog(config, rng)
    slotting = build_slotting_plan(config, catalog, rng)
    forecasts = build_forecasts(config, slotting, rng)

    catalog.to_parquet(targets["sku_catalog"], index=False)
    slotting.to_parquet(targets["slotting_plan"], index=False)
    forecasts.to_parquet(targets["forecasts"], index=False)
    return targets
