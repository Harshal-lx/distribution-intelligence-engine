"""Leakage-free Poisson survival & behavioural feature builder.

At the end of every operating day ``d`` the engine computes, for every bin with
``book_stock > 0``, a feature vector that only uses observations with
``timestamp <= end of day d``.

Primary statistical signal (homogeneous Poisson zero-pick survival):

    P_zero(b, t_b) = P(N(t_b) = 0 | book_stock > 0) = exp(-lambda_{s,i} * t_b)

with ``lambda_{s,i}`` the expected daily demand of the SKU in that store and
``t_b`` the (fractional) operating days elapsed since the last successful pick.
The capped negative log-survival ``min(lambda * t_b, 25.0)`` is also produced so
tree-based models never overflow.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import (
    NS_PER_DAY,
    NS_PER_HOUR,
    build_paths,
    ensure_directory,
    setting,
)

FEATURE_COLUMNS: list[str] = [
    "expected_daily_demand",
    "zero_sale_prob",
    "neg_log_survival",
    "days_since_last_pick",
    "inf_count_24h",
    "inf_count_72h",
    "pick_fulfillment_ratio_7d",
    "days_since_last_audit",
    "neighbor_confusion_score",
    "book_stock_ratio",
]

CONTRACT_COLUMNS: list[str] = [
    "date",
    "store_id",
    "bin_id",
    "sku_id",
    "book_stock",
    *FEATURE_COLUMNS,
    "is_phantom",
]

SURVIVAL_CAP = 25.0


def poisson_zero_sale_prob(
    expected_daily_demand: Any, days_since_last_pick: Any
) -> np.ndarray:
    """``exp(-lambda * t)`` - probability of zero picks purely by chance."""
    lam = np.clip(np.asarray(expected_daily_demand, dtype="float64"), 0.0, None)
    elapsed = np.clip(np.asarray(days_since_last_pick, dtype="float64"), 0.0, None)
    with np.errstate(under="ignore"):
        prob = np.exp(-lam * elapsed)
    return np.clip(prob, 1e-300, 1.0)


def neg_log_survival(expected_daily_demand: Any, days_since_last_pick: Any) -> np.ndarray:
    """``min(lambda * t, 25.0)`` - numerically stable severity score."""
    lam = np.clip(np.asarray(expected_daily_demand, dtype="float64"), 0.0, None)
    elapsed = np.clip(np.asarray(days_since_last_pick, dtype="float64"), 0.0, None)
    return np.minimum(lam * elapsed, SURVIVAL_CAP)


def _expected_demand(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Causal 7-day trailing mean of the p50 forecast per store/SKU."""
    frame = forecasts.sort_values(["store_id", "sku_id", "date"], kind="mergesort").copy()
    frame["expected_daily_demand"] = frame.groupby(["store_id", "sku_id"], sort=False)["p50"].transform(
        lambda values: values.rolling(7, min_periods=1).mean()
    )
    return frame[["date", "store_id", "sku_id", "expected_daily_demand"]]


def build_survival_features(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build ``data/processed/bin_audit_features.parquet`` (daily bin matrix)."""
    paths = paths or build_paths(config)
    raw_dir = ensure_directory(paths["raw_dir"])
    processed_dir = ensure_directory(paths["processed_dir"])
    output = processed_dir / "bin_audit_features.parquet"
    if output.exists() and not force:
        return {"features": output}

    pick_logs = pd.read_parquet(raw_dir / "pick_logs.parquet")
    ground_truth = pd.read_parquet(processed_dir / "bin_ground_truth.parquet")
    slotting = pd.read_parquet(raw_dir / "slotting_plan.parquet")
    forecasts = pd.read_parquet(raw_dir / "forecasts.parquet")

    hours = int(setting(config, "phantom_detection", "operating_hours_per_day", default=16))
    start_hour = int(setting(config, "phantom_detection", "operating_start_hour", default=8))
    sim_days = int(setting(config, "phantom_detection", "simulation_days", default=60))
    start_date = pd.Timestamp(setting(config, "phantom_detection", "start_date", default="2026-01-05"))

    all_dates = pd.date_range(start_date, periods=sim_days, freq="D")
    day_end_index = pd.Index(all_dates)
    day_end_ns = np.asarray(
        np.asarray(all_dates.values, dtype="datetime64[ns]") + np.timedelta64(1, "D"),
        dtype="datetime64[ns]",
    ).view("int64")
    day_end_lookup = pd.Series(day_end_ns, index=day_end_index)
    sim_start_ns = int(
        np.datetime64(start_date + pd.Timedelta(hours=start_hour), "ns").astype("int64")
    )

    pick_logs = pick_logs.sort_values(["timestamp", "store_id", "bin_id"], kind="mergesort")
    log_groups = {
        (store_id, bin_id): group
        for (store_id, bin_id), group in pick_logs.groupby(["store_id", "bin_id"], sort=True)
    }

    frames: list[pd.DataFrame] = []
    for (store_id, bin_id), truth_group in ground_truth.groupby(["store_id", "bin_id"], sort=True):
        truth_group = truth_group.sort_values("date", kind="mergesort")
        boundaries = day_end_lookup.reindex(truth_group["date"]).to_numpy(dtype="int64")
        events = log_groups.get((store_id, bin_id))

        if events is None or events.empty:
            last_pick_ns = np.full(boundaries.shape, sim_start_ns, dtype="int64")
            inf_24 = np.zeros(boundaries.shape, dtype="int64")
            inf_72 = np.zeros(boundaries.shape, dtype="int64")
            ratio = np.zeros(boundaries.shape, dtype="float64")
        else:
            event_ns = np.ascontiguousarray(events["timestamp"].to_numpy()).astype("datetime64[ns]").view("int64")
            ordered = events["ordered_qty"].to_numpy(dtype="int64")
            picked = events["picked_qty"].to_numpy(dtype="int64")
            inf_flags = events["inf_flag"].to_numpy(dtype=bool)

            pick_ns = event_ns[picked > 0]
            inf_ns = event_ns[inf_flags]

            if pick_ns.size:
                positions = np.searchsorted(pick_ns, boundaries, side="right") - 1
                last_pick_ns = np.where(
                    positions >= 0, pick_ns[np.clip(positions, 0, None)], sim_start_ns
                ).astype("int64")
            else:
                last_pick_ns = np.full(boundaries.shape, sim_start_ns, dtype="int64")

            def _count_within(window_ns: int) -> np.ndarray:
                if inf_ns.size == 0:
                    return np.zeros(boundaries.shape, dtype="int64")
                upper = np.searchsorted(inf_ns, boundaries, side="right")
                lower = np.searchsorted(inf_ns, boundaries - window_ns, side="right")
                return (upper - lower).astype("int64")

            inf_24 = _count_within(24 * NS_PER_HOUR)
            inf_72 = _count_within(72 * NS_PER_HOUR)

            cumulative_ordered = np.concatenate(([0], np.cumsum(ordered, dtype="int64")))
            cumulative_picked = np.concatenate(([0], np.cumsum(picked, dtype="int64")))
            upper_idx = np.searchsorted(event_ns, boundaries, side="right")
            lower_idx = np.searchsorted(event_ns, boundaries - 7 * NS_PER_DAY, side="right")
            ordered_7d = cumulative_ordered[upper_idx] - cumulative_ordered[lower_idx]
            picked_7d = cumulative_picked[upper_idx] - cumulative_picked[lower_idx]
            ratio = picked_7d / np.maximum(1, ordered_7d).astype("float64")

        frames.append(
            pd.DataFrame(
                {
                    "date": truth_group["date"].to_numpy(),
                    "store_id": store_id,
                    "bin_id": bin_id,
                    "sku_id": truth_group["sku_id"].to_numpy(),
                    "book_stock": truth_group["book_stock"].to_numpy(dtype="int64"),
                    "days_since_last_pick": np.maximum(
                        (boundaries - last_pick_ns) / float(NS_PER_DAY), 0.0
                    ),
                    "inf_count_24h": inf_24,
                    "inf_count_72h": inf_72,
                    "pick_fulfillment_ratio_7d": ratio,
                    "days_since_last_audit": truth_group["days_since_last_audit"].to_numpy(dtype="int64"),
                    "is_phantom": truth_group["is_phantom"].to_numpy(dtype=bool),
                }
            )
        )

    features = pd.concat(frames, ignore_index=True)
    features["date"] = pd.to_datetime(features["date"])

    slotting_view = slotting[["store_id", "bin_id", "max_unit_capacity", "neighbor_confusion_score"]]
    features = features.merge(slotting_view, on=["store_id", "bin_id"], how="left")
    features = features.merge(_expected_demand(forecasts), on=["date", "store_id", "sku_id"], how="left")

    features["neighbor_confusion_score"] = features["neighbor_confusion_score"].fillna(0.0)
    features["expected_daily_demand"] = features["expected_daily_demand"].fillna(0.0)
    features["book_stock_ratio"] = features["book_stock"].to_numpy(dtype="float64") / np.maximum(
        1.0, features["max_unit_capacity"].to_numpy(dtype="float64")
    )
    features["zero_sale_prob"] = poisson_zero_sale_prob(
        features["expected_daily_demand"], features["days_since_last_pick"]
    )
    features["neg_log_survival"] = neg_log_survival(
        features["expected_daily_demand"], features["days_since_last_pick"]
    )

    ## Zero book stock is an expected stock-out, never phantom inventory.
    features = features[features["book_stock"] > 0].copy()
    features = features.sort_values(["date", "store_id", "bin_id"], kind="mergesort").reset_index(drop=True)

    features["is_phantom"] = features["is_phantom"].astype(bool)
    features["inf_count_24h"] = features["inf_count_24h"].astype("int64")
    features["inf_count_72h"] = features["inf_count_72h"].astype("int64")
    features["days_since_last_audit"] = features["days_since_last_audit"].astype("int64")
    for column in (
        "expected_daily_demand",
        "zero_sale_prob",
        "neg_log_survival",
        "days_since_last_pick",
        "pick_fulfillment_ratio_7d",
        "neighbor_confusion_score",
        "book_stock_ratio",
    ):
        features[column] = features[column].astype("float64")

    features = features[CONTRACT_COLUMNS]
    features.to_parquet(output, index=False)
    return {"features": output}
