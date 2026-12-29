"""Deterministic 60-day bin-level MFC operations simulator.

Covers ``simulation_days`` days x ``operating_hours_per_day`` active hours for
every active bin of ``slotting_plan.parquet`` and injects three realistic
phantom-inventory failure modes:

1. **Misplacement / adjacent swap** - physical stock becomes 0 while the WMS
   keeps positive book stock. The injection probability scales with Module 1's
   ``neighbor_confusion_score``: ``p_swap = p0 * (1 + 2 * S_neighbor)``.
2. **Unlogged damage / shrinkage** - physical stock drops to 0, book stock stays
   positive because the picker never logged the damage.
3. **Buried stock** - physical stock is unreachable, so pick attempts log
   ``inf_flag`` with probability ``inf_report_probability`` (0.65). The remaining
   attempts stay silent, leaving only a zero-pick trail.

A compromised bin stays ``is_phantom`` until a scheduled cycle count reconciles
``book_stock = physical_stock``. Replenishment refills book stock only while a
bin is compromised (the units are physically lost), which is exactly why phantom
stock persists in real MFCs.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import (
    NS_PER_DAY,
    NS_PER_HOUR,
    NS_PER_SECOND,
    build_paths,
    ensure_directory,
    setting,
)

PICK_LOG_COLUMNS: list[str] = [
    "timestamp",
    "store_id",
    "bin_id",
    "sku_id",
    "ordered_qty",
    "picked_qty",
    "inf_flag",
    "book_stock_after",
    "is_phantom_ground_truth",
]

GROUND_TRUTH_COLUMNS: list[str] = [
    "date",
    "store_id",
    "bin_id",
    "sku_id",
    "book_stock",
    "physical_stock",
    "is_phantom",
    "audited_today",
    "days_since_last_audit",
    "fault_injected_ts",
]


def _simulate_store(
    store_id: str,
    bins: pd.DataFrame,
    forecast_p50: pd.DataFrame,
    dates: pd.DatetimeIndex,
    det: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[list[tuple], pd.DataFrame]:
    """Simulate one store and return pick-event records and ground-truth rows."""
    sim_days = len(dates)
    hours = int(det["operating_hours_per_day"])
    start_hour = int(det["operating_start_hour"])
    inf_prob = float(det["inf_report_probability"])
    sweep = int(det["audit_sweep_bins_per_day"])
    qty2_prob = float(det["qty_two_or_more_probability"])
    reorder_ratio = float(det["reorder_point_ratio"])
    replen_ratio = float(det["replenishment_target_ratio"])
    p0 = float(det["base_fault_rate_per_day"])
    neighbor_mult = float(det["neighbor_swap_multiplier"])

    n = len(bins)
    bin_ids = bins["bin_id"].to_numpy()
    sku_ids = bins["sku_id"].to_numpy()
    caps = bins["max_unit_capacity"].to_numpy().astype("int64")
    scores = bins["neighbor_confusion_score"].to_numpy(dtype="float64")

    date_ns = np.asarray(dates.values, dtype="datetime64[ns]").view("int64")
    window_start_ns = date_ns + start_hour * NS_PER_HOUR
    window_len_ns = hours * NS_PER_HOUR

    demand_matrix = (
        forecast_p50.reindex(index=dates).reindex(columns=sku_ids).fillna(0.0).to_numpy(dtype="float64")
    )

    book = np.round(
        caps * rng.uniform(float(det["initial_stock_min_ratio"]), float(det["initial_stock_max_ratio"]), n)
    ).astype("int64")
    physical = book.copy()
    phantom = np.zeros(n, dtype=bool)
    fault_ns = np.full(n, -1, dtype="int64")
    last_audit_day = np.full(n, -1, dtype="int64")
    reorder_point = np.maximum(1, np.round(caps * reorder_ratio)).astype("int64")
    replen_target = np.maximum(1, np.round(caps * replen_ratio)).astype("int64")
    p_fault = np.clip(p0 * (1.0 + neighbor_mult * scores), 0.0, 1.0)

    records: list[tuple] = []
    daily_frames: list[pd.DataFrame] = []
    audit_pointer = 0

    for d in range(sim_days):
        day = dates[d]
        w_start = int(window_start_ns[d])
        w_end = w_start + window_len_ns

        ## --- 1. Ground-truth fault injection (start-of-day draw) ---
        draw_offset_seconds = rng.integers(0, hours * 3600, n)
        new_fault = (~phantom) & (rng.random(n) < p_fault)
        if new_fault.any():
            phantom[new_fault] = True
            fault_ns[new_fault] = w_start + draw_offset_seconds[new_fault].astype("int64") * NS_PER_SECOND
        injected_today = np.full(n, -1, dtype="int64")
        injected_today[new_fault] = fault_ns[new_fault]

        ## --- 2. Daily demand -> individual orders spread over active hours ---
        n_orders = rng.poisson(np.clip(demand_matrix[d], 0.0, 50.0)).astype("int64")
        for b in np.flatnonzero(n_orders > 0):
            k = int(n_orders[b])
            offsets = rng.integers(0, window_len_ns // NS_PER_SECOND, k).astype("int64")
            order_ts = np.sort(w_start + offsets * NS_PER_SECOND)
            qty = np.where(rng.random(k) < qty2_prob, 2, 1).astype("int64")
            is_phantom_bin = bool(phantom[b])
            fault_ts = int(fault_ns[b])
            for j in range(k):
                ts = int(order_ts[j])
                ordered = int(qty[j])
                if is_phantom_bin and ts >= fault_ts:
                    physical[b] = 0
                    picked = 0
                    inf = bool(rng.random() < inf_prob)
                elif physical[b] >= 1:
                    picked = int(min(ordered, int(physical[b])))
                    inf = False
                    book[b] -= picked
                    physical[b] -= picked
                else:
                    ## genuine stock-out with zero book stock: not an INF event
                    picked = 0
                    inf = False
                records.append(
                    (
                        ts,
                        store_id,
                        bin_ids[b],
                        sku_ids[b],
                        ordered,
                        picked,
                        inf,
                        int(book[b]),
                        bool(phantom[b]),
                    )
                )

        ## --- 3. End-of-day replenishment ---
        needs_refill = book < reorder_point
        if needs_refill.any():
            book[needs_refill] = replen_target[needs_refill]
            healthy = needs_refill & (~phantom)
            physical[healthy] = replen_target[healthy]
        physical[phantom] = 0

        ## --- 4. Scheduled cycle count sweep (round-robin in bin_id order) ---
        audited = np.zeros(n, dtype=bool)
        if sweep > 0:
            idx = (audit_pointer + np.arange(sweep)) % n
            audit_pointer = (audit_pointer + sweep) % n
            audited[idx] = True
            last_audit_day[idx] = d
            cleared = idx[phantom[idx]]
            if cleared.size:
                ## reconciliation: book stock is corrected down to physical stock
                book[cleared] = 0
                physical[cleared] = 0
                phantom[cleared] = False
                fault_ns[cleared] = -1

        days_since_audit = np.where(last_audit_day >= 0, d - last_audit_day, d + 1).astype("int64")
        daily_frames.append(
            pd.DataFrame(
                {
                    "date": day,
                    "store_id": store_id,
                    "bin_id": bin_ids,
                    "sku_id": sku_ids,
                    "book_stock": book.astype("int64"),
                    "physical_stock": physical.astype("int64"),
                    "is_phantom": phantom.astype(bool),
                    "audited_today": audited,
                    "days_since_last_audit": days_since_audit,
                    "fault_injected_ts": injected_today,
                }
            )
        )

    ground_truth = pd.concat(daily_frames, ignore_index=True)
    return records, ground_truth


def simulate_operations(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run the simulator and persist ``pick_logs`` + internal ground truth."""
    paths = paths or build_paths(config)
    raw_dir = ensure_directory(paths["raw_dir"])
    processed_dir = ensure_directory(paths["processed_dir"])
    targets = {
        "pick_logs": raw_dir / "pick_logs.parquet",
        "ground_truth": processed_dir / "bin_ground_truth.parquet",
    }
    if not force and all(path.exists() for path in targets.values()):
        return targets

    for filename in ("sku_catalog.parquet", "slotting_plan.parquet", "forecasts.parquet"):
        source = raw_dir / filename
        if not source.exists():
            raise FileNotFoundError(
                f"Missing raw input {source}. Run sample_inputs.ensure_sample_inputs() first."
            )

    det = config["phantom_detection"]
    seed = int(setting(config, "phantom_detection", "random_seed", default=42))
    rng = np.random.default_rng(seed)
    sim_days = int(det["simulation_days"])
    start = pd.Timestamp(det["start_date"])
    dates = pd.date_range(start, periods=sim_days, freq="D")

    slotting = pd.read_parquet(raw_dir / "slotting_plan.parquet")
    forecasts = pd.read_parquet(raw_dir / "forecasts.parquet")

    all_records: list[tuple] = []
    all_truth: list[pd.DataFrame] = []
    for store_id in sorted(slotting["store_id"].unique()):
        store_bins = slotting[slotting["store_id"] == store_id].sort_values("bin_id").reset_index(drop=True)
        store_forecast = forecasts[forecasts["store_id"] == store_id]
        forecast_p50 = store_forecast.pivot(index="date", columns="sku_id", values="p50").sort_index()
        records, truth = _simulate_store(store_id, store_bins, forecast_p50, dates, det, rng)
        all_records.extend(records)
        all_truth.append(truth)

    pick_logs = pd.DataFrame.from_records(
        all_records,
        columns=[
            "timestamp_ns",
            "store_id",
            "bin_id",
            "sku_id",
            "ordered_qty",
            "picked_qty",
            "inf_flag",
            "book_stock_after",
            "is_phantom_ground_truth",
        ],
    )
    pick_logs["timestamp"] = pd.to_datetime(pick_logs.pop("timestamp_ns"), unit="ns")
    for column in ("ordered_qty", "picked_qty", "book_stock_after"):
        pick_logs[column] = pick_logs[column].astype("int64")
    pick_logs["inf_flag"] = pick_logs["inf_flag"].astype(bool)
    pick_logs["is_phantom_ground_truth"] = pick_logs["is_phantom_ground_truth"].astype(bool)
    pick_logs = (
        pick_logs[PICK_LOG_COLUMNS]
        .sort_values(["timestamp", "store_id", "bin_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    ground_truth = pd.concat(all_truth, ignore_index=True)
    ground_truth["date"] = pd.to_datetime(ground_truth["date"])
    fault_values = ground_truth["fault_injected_ts"].to_numpy(dtype="int64")
    fault_series = pd.Series(pd.NaT, index=ground_truth.index, dtype="datetime64[ns]")
    if (fault_values >= 0).any():
        fault_series.loc[fault_values >= 0] = pd.to_datetime(fault_values[fault_values >= 0], unit="ns")
    ground_truth["fault_injected_ts"] = fault_series
    ground_truth["is_phantom"] = ground_truth["is_phantom"].astype(bool)
    ground_truth["audited_today"] = ground_truth["audited_today"].astype(bool)
    for column in ("book_stock", "physical_stock", "days_since_last_audit"):
        ground_truth[column] = ground_truth[column].astype("int64")
    ground_truth = ground_truth[GROUND_TRUTH_COLUMNS].sort_values(
        ["date", "store_id", "bin_id"], kind="mergesort"
    ).reset_index(drop=True)

    pick_logs.to_parquet(targets["pick_logs"], index=False)
    ground_truth.to_parquet(targets["ground_truth"], index=False)
    return targets
