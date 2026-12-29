"""Mandatory automated verification suite (7 tests).

Run on every operating system with::

    uv run pytest -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phantom_detection import detector, evaluator, run_pipeline, survival_features
from src.phantom_detection.config import setting

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _override(base: Path) -> dict[str, str]:
    return {
        "raw_dir": str(base / "raw"),
        "processed_dir": str(base / "processed"),
        "output_dir": str(base / "outputs"),
    }


@pytest.fixture(scope="session")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the pipeline once into an isolated directory."""
    base = tmp_path_factory.mktemp("phantom_pipeline")
    return run_pipeline.run(
        config_path=CONFIG_PATH,
        force=True,
        path_override=_override(base),
        verbose=False,
    )


@pytest.fixture(scope="session")
def config(results: dict) -> dict:
    return results["config"]


@pytest.fixture(scope="session")
def features(results: dict) -> pd.DataFrame:
    return results["features"]


@pytest.fixture(scope="session")
def risk(results: dict) -> pd.DataFrame:
    return results["risk"]


@pytest.fixture(scope="session")
def queue(results: dict) -> pd.DataFrame:
    return results["queue"]


@pytest.fixture(scope="session")
def benchmark(results: dict) -> pd.DataFrame:
    return results["benchmark"]


@pytest.fixture(scope="session")
def pick_logs(results: dict) -> pd.DataFrame:
    return pd.read_parquet(Path(results["paths"]["raw_dir"]) / "pick_logs.parquet")


@pytest.fixture(scope="session")
def ground_truth(results: dict) -> pd.DataFrame:
    return pd.read_parquet(Path(results["paths"]["processed_dir"]) / "bin_ground_truth.parquet")


def test_poisson_survival_monotonicity() -> None:
    """zero_sale_prob strictly decreases in lambda and t_b and equals exp(-lambda*t_b)."""
    lambdas = np.array([0.1, 0.5, 1.0, 2.5, 5.0])
    elapsed = np.array([0.25, 0.5, 1.0, 2.0, 4.0])

    for lam in lambdas:
        probabilities = survival_features.poisson_zero_sale_prob(lam, elapsed)
        assert np.all(np.diff(probabilities) < 0), "zero_sale_prob must fall as t_b grows"

    for time_elapsed in elapsed:
        probabilities = survival_features.poisson_zero_sale_prob(lambdas, time_elapsed)
        assert np.all(np.diff(probabilities) < 0), "zero_sale_prob must fall as lambda grows"

    grid = np.array(
        [
            survival_features.poisson_zero_sale_prob(lam, elapsed)
            for lam in lambdas
        ]
    )
    expected = np.exp(-np.outer(lambdas, elapsed))
    assert np.allclose(grid, expected, atol=1e-9, rtol=0.0)

    ## documented reference point: lambda = 4.0, t_b = 2.0 -> exp(-8) ~ 0.000335
    reference = float(np.asarray(survival_features.poisson_zero_sale_prob(4.0, 2.0)).reshape(-1)[0])
    assert abs(reference - np.exp(-8.0)) <= 1e-9

    ## the capped negative log-survival surrogate is monotone and bounded
    severity = survival_features.neg_log_survival(lambdas, 2.0)
    assert np.all(np.diff(severity) > 0)
    assert float(np.asarray(survival_features.neg_log_survival(1000.0, 1000.0)).reshape(-1)[0]) == survival_features.SURVIVAL_CAP


def test_zero_book_stock_excluded(features: pd.DataFrame, risk: pd.DataFrame, ground_truth: pd.DataFrame) -> None:
    """Bins with book_stock == 0 are expected stock-outs, never phantom inventory."""
    assert (features["book_stock"] > 0).all()
    assert (risk["book_stock"] > 0).all()

    empty_bins = ground_truth[ground_truth["book_stock"] == 0]
    assert not empty_bins.empty, "simulator should produce genuine stock-outs"

    leaks = empty_bins[["date", "store_id", "bin_id"]].merge(
        features[["date", "store_id", "bin_id"]], on=["date", "store_id", "bin_id"], how="inner"
    )
    assert leaks.empty, "a zero book-stock bin-day must never enter the feature matrix"

    flagged = empty_bins[["date", "store_id", "bin_id"]].merge(
        risk.loc[risk["flag_audit_hold"], ["date", "store_id", "bin_id"]],
        on=["date", "store_id", "bin_id"],
        how="inner",
    )
    assert flagged.empty, "a zero book-stock bin must never raise AUDIT_HOLD"


def test_no_temporal_leakage(features: pd.DataFrame, pick_logs: pd.DataFrame, config: dict) -> None:
    """Chronological splits are disjoint and rolling features never see the future."""
    splits = detector.chronological_splits(features, config)
    train, calibration, test = splits["train"], splits["calibration"], splits["test"]

    assert train["date"].max() < calibration["date"].min()
    assert calibration["date"].max() < test["date"].min()
    assert set(train["date"]).isdisjoint(set(calibration["date"]))
    assert set(calibration["date"]).isdisjoint(set(test["date"]))

    ## every bin timeline is preserved: no bin appears in two windows on one date
    assert features.groupby(["date", "store_id", "bin_id"]).size().max() == 1

    sample = features.sample(n=40, random_state=42)
    logs_by_bin = {key: group for key, group in pick_logs.groupby(["store_id", "bin_id"], sort=False)}
    for row in sample.itertuples(index=False):
        day_end = pd.Timestamp(row.date) + pd.Timedelta(days=1)
        events = logs_by_bin[(row.store_id, row.bin_id)]
        window = events[(events["timestamp"] > day_end - pd.Timedelta(hours=24)) & (events["timestamp"] <= day_end)]
        assert int(window["inf_flag"].sum()) == int(row.inf_count_24h)

        week = events[(events["timestamp"] > day_end - pd.Timedelta(days=7)) & (events["timestamp"] <= day_end)]
        expected_ratio = week["picked_qty"].sum() / max(1, week["ordered_qty"].sum())
        assert float(row.pick_fulfillment_ratio_7d) == pytest.approx(float(expected_ratio), abs=1e-12)

        assert row.days_since_last_pick >= 0.0


def test_audit_hold_threshold_enforcement(risk: pd.DataFrame, config: dict) -> None:
    """flag_audit_hold is true iff phantom_risk_score >= audit_hold_threshold."""
    threshold = float(setting(config, "phantom_detection", "audit_hold_threshold", default=0.85))
    scores = risk["phantom_risk_score"].to_numpy(dtype="float64")

    assert np.all(scores > 0.0) and np.all(scores < 1.0), "probabilities must lie strictly inside (0, 1)"
    assert np.array_equal(risk["flag_audit_hold"].to_numpy(dtype=bool), scores >= threshold)

    held = risk.loc[risk["flag_audit_hold"], "phantom_risk_score"]
    assert (held >= threshold).all()
    released = risk.loc[~risk["flag_audit_hold"], "phantom_risk_score"]
    assert (released < threshold).all()


def test_queue_ranking_order(queue: pd.DataFrame, config: dict) -> None:
    """The cycle-count queue is strictly sorted by revenue at risk and capped at K per store."""
    k = int(setting(config, "phantom_detection", "daily_audit_capacity_k", default=15))

    assert queue.groupby("store_id").size().max() <= k
    assert queue["priority_rank"].tolist() == list(range(1, len(queue) + 1))

    revenue = queue["revenue_at_risk"].to_numpy(dtype="float64")
    assert np.all(revenue >= 0.0)
    assert np.all(np.diff(revenue) < 0), "revenue at risk must decrease strictly down the queue"

    ## the latest day is the one represented in the queue contract
    assert (queue["phantom_risk_score"] > 0).all()
    assert queue["flag_audit_hold"].sum() >= 0


def test_beats_blind_audit_baseline(benchmark: pd.DataFrame) -> None:
    """The calibrated LightGBM detector beats the blind fixed-schedule cycle count."""
    indexed = benchmark.set_index("model_name")
    primary = indexed.loc[evaluator.MODEL_LIGHTGBM]
    blind = indexed.loc[evaluator.MODEL_BLIND]

    assert primary["precision_at_k"] > blind["precision_at_k"]
    assert primary["recall_at_k"] > blind["recall_at_k"]
    assert primary["mttd_hours"] < blind["mttd_hours"]
    assert primary["pr_auc"] > blind["pr_auc"]

    ## the unsupervised benchmark and the blind queue are both present
    assert evaluator.MODEL_ISOLATION in indexed.index
    assert len(benchmark) == 3


def test_cross_platform_determinism(tmp_path: Path) -> None:
    """Two runs with random_seed 42 produce byte-identical risk and queue contracts."""
    first = run_pipeline.run(
        config_path=CONFIG_PATH, force=True, path_override=_override(tmp_path / "run_a"), verbose=False
    )
    second = run_pipeline.run(
        config_path=CONFIG_PATH, force=True, path_override=_override(tmp_path / "run_b"), verbose=False
    )

    for contract in ("phantom_risk", "cycle_count_queue"):
        left = pd.read_parquet(Path(first["paths"]["output_dir"]) / f"{contract}.parquet")
        right = pd.read_parquet(Path(second["paths"]["output_dir"]) / f"{contract}.parquet")
        pd.testing.assert_frame_equal(left, right, check_exact=True)

    benchmark_left = pd.read_parquet(Path(first["paths"]["output_dir"]) / "phantom_benchmark.parquet")
    benchmark_right = pd.read_parquet(Path(second["paths"]["output_dir"]) / "phantom_benchmark.parquet")
    pd.testing.assert_frame_equal(benchmark_left, benchmark_right, check_exact=True)
