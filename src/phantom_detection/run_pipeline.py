"""End-to-end CLI entrypoint for standalone execution.

Usage (from the repository root, always through ``uv``)::

    uv run python -m src.phantom_detection.run_pipeline
    uv run python -m src.phantom_detection.run_pipeline --force
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from . import audit_queue, detector, evaluator, pick_simulator, sample_inputs, survival_features
from .config import (
    PATH_KEYS,
    build_paths,
    currency_symbol,
    ensure_utf8_stdout,
    load_config,
    setting,
)


def _print_benchmark(benchmark: pd.DataFrame) -> None:
    display = benchmark.copy()
    display.columns = [
        "model",
        "precision@K",
        "recall@K",
        "PR-AUC",
        "MTTD (h)",
        "audit effort reduction (%)",
    ]
    print("\nBenchmark on the hold-out window")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def run(
    config_path: str | Path | None = None,
    force: bool = False,
    path_override: Mapping[str, str | Path] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full pipeline and return the produced paths and key frames."""
    config = load_config(config_path)
    paths = build_paths(config, path_override)
    symbol = currency_symbol(config)
    _ = symbol  # display currency available to callers

    if verbose:
        print("Module 2 - Phantom Inventory & Misplacement Detection Engine")
        for key in PATH_KEYS:
            print(f"  {key:<14} {paths[key]}")

    sample_inputs.ensure_sample_inputs(config, paths, force=force)
    if verbose:
        print("\n[1/5] Simulating 60-day bin-level operations with ground-truth faults ...")
    pick_simulator.simulate_operations(config, paths, force=force)

    if verbose:
        print("[2/5] Engineering leakage-free survival and behavioural features ...")
    survival_features.build_survival_features(config, paths, force=force)

    if verbose:
        print("[3/5] Training calibrated LightGBM, IsolationForest and SHAP explainer ...")
    detector.run_detector(config, paths, force=force)

    if verbose:
        print("[4/5] Ranking the daily audit queue and AUDIT_HOLD flags ...")
    audit_queue.run_audit_queue(config, paths, force=force)

    if verbose:
        print("[5/5] Benchmarking against the blind fixed-schedule cycle count ...")
    evaluator.run_evaluator(config, paths, force=force)

    features = pd.read_parquet(paths["processed_dir"] / "bin_audit_features.parquet")
    risk = pd.read_parquet(paths["output_dir"] / "phantom_risk.parquet")
    queue = pd.read_parquet(paths["output_dir"] / "cycle_count_queue.parquet")
    benchmark = pd.read_parquet(paths["output_dir"] / "phantom_benchmark.parquet")

    threshold = float(setting(config, "phantom_detection", "audit_hold_threshold", default=0.85))
    if verbose:
        print("\nSummary")
        print(f"  bin-day rows            : {len(features):,}")
        print(f"  phantom bin-day rate    : {100 * features['is_phantom'].mean():.2f}%")
        print(f"  bins on AUDIT_HOLD      : {int(risk['flag_audit_hold'].sum())} (threshold {threshold})")
        print(
            "  revenue at risk (latest) : "
            f"{symbol}{queue['revenue_at_risk'].sum():,.2f}/day across {len(queue)} prioritised audits"
        )
        _print_benchmark(benchmark)
        print("\nTop of today's cycle-count queue")
        preview = queue.head(5).copy()
        preview["revenue_at_risk"] = preview["revenue_at_risk"].map(lambda value: f"{symbol}{value:,.2f}")
        print(preview.to_string(index=False))
        print("\nOutputs written to:", paths["output_dir"])

    return {
        "config": config,
        "paths": paths,
        "features": features,
        "risk": risk,
        "queue": queue,
        "benchmark": benchmark,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI wrapper used by ``uv run python -m src.phantom_detection.run_pipeline``."""
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Phantom inventory detection pipeline")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--force", action="store_true", help="regenerate every artifact")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    override = {
        key: value
        for key, value in (
            ("raw_dir", args.raw_dir),
            ("processed_dir", args.processed_dir),
            ("output_dir", args.output_dir),
        )
        if value is not None
    }
    run(config_path=args.config, force=args.force, path_override=override or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
