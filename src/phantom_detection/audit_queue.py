"""Revenue-at-risk audit prioritisation and AUDIT_HOLD flag generation.

Ranking audits by probability alone wastes labour on slow-moving SKUs, so every
active bin is ranked by Expected Daily Revenue at Risk:

    RevenueAtRisk_b = p_hat_b * lambda_{s,i} * unit_price_i

The top ``daily_audit_capacity_k`` bins per facility form the daily cycle-count
queue, and any bin with ``p_hat >= audit_hold_threshold`` raises
``flag_audit_hold`` which Module 1 propagates to ``bin_master.audit_hold`` so
put-away routing is blocked until the bin is physically verified.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import build_paths, ensure_directory, setting

QUEUE_COLUMNS: list[str] = [
    "priority_rank",
    "store_id",
    "bin_id",
    "sku_id",
    "phantom_risk_score",
    "revenue_at_risk",
    "top_reason",
    "flag_audit_hold",
]


def revenue_at_risk(risk: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Join unit price and compute expected daily revenue at risk (₹/day)."""
    prices = catalog[["sku_id", "unit_price"]]
    frame = risk.merge(prices, on="sku_id", how="left")
    if frame["unit_price"].isna().any():
        missing = sorted(frame.loc[frame["unit_price"].isna(), "sku_id"].unique())
        raise ValueError(f"sku_catalog is missing unit_price for: {missing[:5]}")
    frame["revenue_at_risk"] = np.round(
        frame["phantom_risk_score"].to_numpy(dtype="float64")
        * frame["expected_daily_demand"].to_numpy(dtype="float64")
        * frame["unit_price"].to_numpy(dtype="float64"),
        6,
    )
    return frame


def daily_topk(frame: pd.DataFrame, k: int, score_column: str = "revenue_at_risk") -> pd.DataFrame:
    """Top-``k`` bins per store per day, ordered deterministically."""
    ordered = frame.sort_values(
        ["date", "store_id", score_column, "phantom_risk_score", "bin_id"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    )
    return ordered.groupby(["date", "store_id"], sort=True).head(int(k)).copy()


def build_daily_queue(
    risk: pd.DataFrame,
    catalog: pd.DataFrame,
    config: Mapping[str, Any],
    score_column: str = "revenue_at_risk",
) -> pd.DataFrame:
    """Full top-K queue per store per day (used for evaluation and MTTD)."""
    k = int(setting(config, "phantom_detection", "daily_audit_capacity_k", default=15))
    frame = revenue_at_risk(risk, catalog) if score_column == "revenue_at_risk" else risk.copy()
    return daily_topk(frame, k, score_column=score_column)


def latest_queue(
    risk: pd.DataFrame, catalog: pd.DataFrame, config: Mapping[str, Any]
) -> pd.DataFrame:
    """Cycle-count queue for the most recent operating day."""
    k = int(setting(config, "phantom_detection", "daily_audit_capacity_k", default=15))
    frame = revenue_at_risk(risk, catalog)
    latest_date = pd.Timestamp(frame["date"].max())
    today = frame[frame["date"] == latest_date]
    selected = daily_topk(today, k, score_column="revenue_at_risk")
    selected = selected.sort_values(
        ["revenue_at_risk", "phantom_risk_score", "store_id", "bin_id"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    selected["priority_rank"] = np.arange(1, len(selected) + 1, dtype="int64")
    return selected[QUEUE_COLUMNS]


def run_audit_queue(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Write ``data/outputs/cycle_count_queue.parquet`` for the latest day."""
    paths = paths or build_paths(config)
    output_dir = ensure_directory(paths["output_dir"])
    target = output_dir / "cycle_count_queue.parquet"
    if target.exists() and not force:
        return {"cycle_count_queue": target}

    risk = pd.read_parquet(output_dir / "phantom_risk.parquet")
    catalog = pd.read_parquet(paths["raw_dir"] / "sku_catalog.parquet")
    queue = latest_queue(risk, catalog, config)

    queue["priority_rank"] = queue["priority_rank"].astype("int64")
    queue["phantom_risk_score"] = queue["phantom_risk_score"].astype("float64")
    queue["revenue_at_risk"] = queue["revenue_at_risk"].astype("float64")
    queue["flag_audit_hold"] = queue["flag_audit_hold"].astype(bool)
    queue.to_parquet(target, index=False)
    return {"cycle_count_queue": target}
