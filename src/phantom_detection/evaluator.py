"""Benchmarking: Precision@K, Recall@K, PR-AUC, MTTD and audit effort reduction.

Three strategies are compared over the hold-out test window:

1. Calibrated LightGBM (supervised, primary model)
2. Isolation Forest (unsupervised anomaly baseline)
3. Blind fixed-schedule cycle count (audit bins sequentially in ``bin_id`` order)

MTTD is reported in operating hours: calendar hours between fault injection and
the first day the bin enters that strategy's top-K queue, scaled by the operating
hours per day (16/24). Faults that never enter a queue inside the hold-out
window cannot have a time-to-detection, so they are excluded from the mean and
their share (detection coverage) is persisted separately for transparency.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import NS_PER_HOUR, build_paths, ensure_directory, setting

BENCHMARK_COLUMNS: list[str] = [
    "model_name",
    "precision_at_k",
    "recall_at_k",
    "pr_auc",
    "mttd_hours",
    "audit_effort_reduction_pct",
]

MODEL_LIGHTGBM = "LightGBM (calibrated)"
MODEL_ISOLATION = "IsolationForest (unsupervised)"
MODEL_BLIND = "Blind sequential cycle count"


def blind_daily_queue(slotting: pd.DataFrame, dates: np.ndarray, k: int) -> pd.DataFrame:
    """Sequential fixed-schedule auditing: ``k`` bins per store per day in bin_id order."""
    rows: list[dict[str, Any]] = []
    for store_id, store_bins in slotting.groupby("store_id", sort=True):
        ordered = np.sort(store_bins["bin_id"].to_numpy())
        if ordered.size == 0:
            continue
        for day_index, date in enumerate(dates):
            start = (day_index * int(k)) % ordered.size
            picks = [ordered[(start + offset) % ordered.size] for offset in range(int(k))]
            for bin_id in picks:
                rows.append({"date": date, "store_id": store_id, "bin_id": bin_id})
    return pd.DataFrame(rows)


def _topk_queue(scores: pd.DataFrame, score_column: str, k: int) -> pd.DataFrame:
    ordered = scores.sort_values(
        ["date", "store_id", score_column, "bin_id"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    return ordered.groupby(["date", "store_id"], sort=True).head(int(k))[
        ["date", "store_id", "bin_id"]
    ].reset_index(drop=True)


def precision_recall(
    queue: pd.DataFrame, truth: pd.DataFrame, test_dates: np.ndarray
) -> tuple[float, float]:
    """Mean daily Precision@K and Recall@K over the hold-out window."""
    truth_window = truth[truth["date"].isin(test_dates)][["date", "store_id", "bin_id", "is_phantom"]]
    merged = queue.merge(truth_window, on=["date", "store_id", "bin_id"], how="left")
    merged["is_phantom"] = merged["is_phantom"].fillna(False).astype(bool)

    per_day = (
        merged.groupby(["date", "store_id"], sort=True)
        .agg(true_positives=("is_phantom", "sum"), audited=("bin_id", "count"))
        .reset_index()
    )
    phantom_per_day = (
        truth_window.groupby(["date", "store_id"], sort=True)["is_phantom"].sum().rename("phantom_total")
    )
    per_day = per_day.merge(phantom_per_day, on=["date", "store_id"], how="left").fillna(0)
    if per_day.empty:
        return 0.0, 0.0
    precision = float((per_day["true_positives"] / per_day["audited"].clip(lower=1)).mean())
    informative = per_day[per_day["phantom_total"] > 0]
    recall = (
        float((informative["true_positives"] / informative["phantom_total"]).mean())
        if not informative.empty
        else 0.0
    )
    return precision, recall


def fault_events(ground_truth: pd.DataFrame, test_dates: np.ndarray) -> pd.DataFrame:
    """Fault injections that occurred inside the hold-out window."""
    window_end = pd.Timestamp(max(test_dates)) + pd.Timedelta(days=1)
    mask = (
        ground_truth["fault_injected_ts"].notna()
        & (ground_truth["date"].isin(test_dates))
        & (ground_truth["fault_injected_ts"] < window_end)
    )
    events = ground_truth.loc[mask, ["date", "store_id", "bin_id", "sku_id", "fault_injected_ts"]].copy()
    return events.sort_values("fault_injected_ts", kind="mergesort").reset_index(drop=True)


def _detection_lookup(queue: pd.DataFrame) -> dict[tuple, pd.Timestamp]:
    return {
        (pd.Timestamp(row.date), row.store_id, row.bin_id): pd.Timestamp(row.date)
        for row in queue.itertuples(index=False)
    }


def mean_time_to_detection(
    queue: pd.DataFrame,
    events: pd.DataFrame,
    test_dates: np.ndarray,
    operating_hours_per_day: int,
) -> tuple[float, float]:
    """Mean operating hours from injection to first top-K entry, plus coverage."""
    if events.empty:
        return 0.0, 0.0
    lookup = _detection_lookup(queue)
    ordered_dates = [pd.Timestamp(d) for d in np.sort(test_dates)]
    hours_per_calendar_hour = float(operating_hours_per_day) / 24.0
    elapsed: list[float] = []
    for event in events.itertuples(index=False):
        injected = pd.Timestamp(event.fault_injected_ts)
        detected_on = None
        for date in ordered_dates:
            if date < pd.Timestamp(event.date):
                continue
            if (date, event.store_id, event.bin_id) in lookup:
                detected_on = date
                break
        if detected_on is None:
            continue
        day_end = detected_on + pd.Timedelta(days=1)
        calendar_hours = (day_end - injected).total_seconds() / 3600.0
        elapsed.append(max(calendar_hours, 0.0) * hours_per_calendar_hour)
    coverage = len(elapsed) / len(events) if len(events) else 0.0
    mttd = float(np.mean(elapsed)) if elapsed else 0.0
    return mttd, float(coverage)


def audit_effort(
    queue: pd.DataFrame,
    events: pd.DataFrame,
    test_dates: np.ndarray,
    target_recall: float,
) -> int:
    """Bins audited until ``target_recall`` of injected faults are surfaced."""
    if events.empty:
        return 0
    lookup = _detection_lookup(queue)
    detected = np.zeros(len(events), dtype=bool)
    total = len(events)
    audited = 0
    per_day_counts = queue.groupby("date", sort=True).size().to_dict()
    for date in [pd.Timestamp(d) for d in np.sort(test_dates)]:
        audited += int(per_day_counts.get(date, 0))
        for i, event in enumerate(events.itertuples(index=False)):
            if detected[i]:
                continue
            if pd.Timestamp(event.date) <= date and (date, event.store_id, event.bin_id) in lookup:
                detected[i] = True
        if detected.mean() >= target_recall:
            return audited
    return audited


def _audited_flag_scores(
    queue: pd.DataFrame, features: pd.DataFrame
) -> np.ndarray:
    """Blind baseline PR-AUC score: 1 if the bin was audited that day."""
    flag = np.zeros(len(features), dtype="float64")
    keys = set(zip(queue["date"], queue["store_id"], queue["bin_id"]))
    for i, row in enumerate(features[["date", "store_id", "bin_id"]].itertuples(index=False)):
        if (row.date, row.store_id, row.bin_id) in keys:
            flag[i] = 1.0
    return flag


def run_evaluator(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Benchmark the three strategies and write ``phantom_benchmark.parquet``."""
    paths = paths or build_paths(config)
    processed_dir = ensure_directory(paths["processed_dir"])
    output_dir = ensure_directory(paths["output_dir"])
    benchmark_path = output_dir / "phantom_benchmark.parquet"
    details_path = processed_dir / "benchmark_details.parquet"
    if benchmark_path.exists() and details_path.exists() and not force:
        return {"phantom_benchmark": benchmark_path, "benchmark_details": details_path}

    det = config["phantom_detection"]
    k = int(det["daily_audit_capacity_k"])
    hours = int(det["operating_hours_per_day"])
    target_recall = float(det["efficiency_target_recall"])

    features = pd.read_parquet(processed_dir / "bin_audit_features.parquet")
    ground_truth = pd.read_parquet(processed_dir / "bin_ground_truth.parquet")
    scores = pd.read_parquet(processed_dir / "bin_model_scores.parquet")
    slotting = pd.read_parquet(paths["raw_dir"] / "slotting_plan.parquet")

    dates = np.sort(features["date"].unique())
    train_days = int(det["train_days"])
    calibration_days = int(det["calibration_days"])
    test_days = int(det["test_days"])
    test_dates = dates[train_days + calibration_days : train_days + calibration_days + test_days]

    test_features = features[features["date"].isin(test_dates)].copy()
    test_scores = scores[scores["date"].isin(test_dates)].copy()
    test_truth = ground_truth[ground_truth["date"].isin(test_dates)].copy()
    events = fault_events(ground_truth, test_dates)

    queues = {
        MODEL_LIGHTGBM: _topk_queue(test_scores, "lgbm_risk_score", k),
        MODEL_ISOLATION: _topk_queue(test_scores, "iso_risk_score", k),
        MODEL_BLIND: blind_daily_queue(slotting[["store_id", "bin_id"]], test_dates, k),
    }
    score_columns = {MODEL_LIGHTGBM: "lgbm_risk_score", MODEL_ISOLATION: "iso_risk_score"}

    blind_effort = audit_effort(queues[MODEL_BLIND], events, test_dates, target_recall)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for model_name, queue in queues.items():
        precision, recall = precision_recall(queue, test_truth, test_dates)
        if model_name == MODEL_BLIND:
            blind_scores = _audited_flag_scores(queue, test_features)
            pr_auc = float(
                average_precision_score(test_features["is_phantom"].to_numpy(dtype=int), blind_scores)
            ) if test_features["is_phantom"].nunique() > 1 else float(test_features["is_phantom"].mean())
            effort = blind_effort
            reduction = 0.0
        else:
            score_values = test_features.merge(
                test_scores[["date", "store_id", "bin_id", score_columns[model_name]]],
                on=["date", "store_id", "bin_id"],
                how="left",
            )[score_columns[model_name]].to_numpy(dtype="float64")
            pr_auc = float(
                average_precision_score(test_features["is_phantom"].to_numpy(dtype=int), score_values)
            )
            effort = audit_effort(queue, events, test_dates, target_recall)
            reduction = (
                float((blind_effort - effort) / blind_effort * 100.0) if blind_effort > 0 else 0.0
            )
        mttd, coverage = mean_time_to_detection(queue, events, test_dates, hours)
        rows.append(
            {
                "model_name": model_name,
                "precision_at_k": round(precision, 6),
                "recall_at_k": round(recall, 6),
                "pr_auc": round(pr_auc, 6),
                "mttd_hours": round(mttd, 4),
                "audit_effort_reduction_pct": round(reduction, 4),
            }
        )
        details.append(
            {
                "model_name": model_name,
                "bins_audited_to_target_recall": int(effort),
                "detection_coverage": round(coverage, 6),
                "faults_injected": int(len(events)),
            }
        )

    benchmark = pd.DataFrame(rows, columns=BENCHMARK_COLUMNS)
    benchmark.to_parquet(benchmark_path, index=False)
    pd.DataFrame(details).to_parquet(details_path, index=False)
    return {"phantom_benchmark": benchmark_path, "benchmark_details": details_path}
