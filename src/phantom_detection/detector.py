"""Calibrated LightGBM detector, Isolation Forest baseline and SHAP explanations.

Design notes
------------
* Splits are strictly chronological (train -> calibration -> hold-out test), so
  no bin timeline is ever split across windows.
* ``LGBMClassifier`` handles class imbalance with ``is_unbalance=True`` and is
  wrapped in ``CalibratedClassifierCV(method="isotonic")`` over the frozen
  estimator, calibrated on the chronological validation slice, so the output is
  a true probability ``p_hat in (0, 1)``.
* ``shap.TreeExplainer`` produces per-bin attributions; the highest positive
  contribution becomes a human-readable ``top_reason`` string.
* ``IsolationForest`` is fitted on the same training window *without* labels and
  its anomaly scores are min-max mapped to ``[0, 1]`` for like-for-like ranking.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

import shap

from .config import build_paths, ensure_directory, setting
from .survival_features import FEATURE_COLUMNS

EPSILON = 1e-6

RISK_COLUMNS: list[str] = [
    "date",
    "store_id",
    "bin_id",
    "sku_id",
    "book_stock",
    "expected_daily_demand",
    "zero_sale_prob",
    "inf_count_24h",
    "phantom_risk_score",
    "top_reason",
    "flag_audit_hold",
]

SCORE_COLUMNS: list[str] = [
    "date",
    "store_id",
    "bin_id",
    "sku_id",
    "lgbm_risk_score",
    "iso_risk_score",
]


@dataclass
class DetectorBundle:
    """Fitted LightGBM classifier plus its isotonic calibration wrapper."""

    model: LGBMClassifier
    calibrated: Any
    explainer: Any
    feature_columns: list[str]


class _IsotonicCalibrator:
    """Fallback calibrator used if ``CalibratedClassifierCV`` is unavailable."""

    def __init__(self, model: LGBMClassifier, isotonic: IsotonicRegression) -> None:
        self.model = model
        self.isotonic = isotonic

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        raw = self.model.predict_proba(features)[:, 1]
        calibrated = self.isotonic.predict(raw)
        return np.column_stack([1.0 - calibrated, calibrated])


def chronological_splits(features: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Split the daily bin matrix into train / calibration / test by calendar date."""
    det = config["phantom_detection"]
    train_days = int(det["train_days"])
    calibration_days = int(det["calibration_days"])
    test_days = int(det["test_days"])

    dates = np.sort(features["date"].unique())
    required = train_days + calibration_days + test_days
    if required > len(dates):
        raise ValueError(
            f"Need {required} simulated days for the chronological split, found {len(dates)}."
        )
    train_dates = dates[:train_days]
    calibration_dates = dates[train_days : train_days + calibration_days]
    test_dates = dates[train_days + calibration_days : required]
    return {
        "dates": dates,
        "train": features[features["date"].isin(train_dates)].copy(),
        "calibration": features[features["date"].isin(calibration_dates)].copy(),
        "test": features[features["date"].isin(test_dates)].copy(),
        "train_dates": train_dates,
        "calibration_dates": calibration_dates,
        "test_dates": test_dates,
    }


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    return frame[FEATURE_COLUMNS].to_numpy(dtype="float64")


def fit_lightgbm(train: pd.DataFrame, config: Mapping[str, Any]) -> LGBMClassifier:
    """Fit the primary supervised classifier on the training window."""
    params = config.get("lightgbm", {}) or {}
    seed = int(setting(config, "phantom_detection", "random_seed", default=42))
    model = LGBMClassifier(
        objective="binary",
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        num_leaves=int(params.get("num_leaves", 15)),
        min_child_samples=int(params.get("min_child_samples", 20)),
        n_jobs=int(params.get("n_jobs", 1)),
        random_state=seed,
        is_unbalance=True,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_matrix(train), train["is_phantom"].to_numpy(dtype=int))
    return model


def calibrate(
    model: LGBMClassifier, calibration: pd.DataFrame
) -> Any:
    """Isotonic calibration on the chronological validation slice."""
    features = _matrix(calibration)
    labels = calibration["is_phantom"].to_numpy(dtype=int)
    if len(np.unique(labels)) < 2:  # pragma: no cover - degenerate slice guard
        return _IsotonicCalibrator(
            model, IsotonicRegression(out_of_bounds="clip", y_min=EPSILON, y_max=1 - EPSILON)
        )
    try:
        from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6

        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
        calibrated.fit(features, labels)
        return calibrated
    except (ImportError, TypeError):  # pragma: no cover - older scikit-learn
        try:
            calibrated = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
            calibrated.fit(features, labels)
            return calibrated
        except (TypeError, ValueError):  # pragma: no cover
            raw = model.predict_proba(features)[:, 1]
            isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            isotonic.fit(raw, labels)
            return _IsotonicCalibrator(model, isotonic)


def train_detector(train: pd.DataFrame, calibration: pd.DataFrame, config: Mapping[str, Any]) -> DetectorBundle:
    """Train LightGBM, calibrate it, and build the SHAP explainer."""
    model = fit_lightgbm(train, config)
    calibrated = calibrate(model, calibration)
    explainer = shap.TreeExplainer(model)
    return DetectorBundle(model=model, calibrated=calibrated, explainer=explainer, feature_columns=list(FEATURE_COLUMNS))


def predict_probability(bundle: DetectorBundle, frame: pd.DataFrame) -> np.ndarray:
    """Calibrated per-bin phantom probability, clipped strictly inside (0, 1)."""
    raw = bundle.calibrated.predict_proba(_matrix(frame))[:, 1]
    return np.clip(np.round(raw, 6), EPSILON, 1.0 - EPSILON)


def shap_matrix(bundle: DetectorBundle, frame: pd.DataFrame) -> np.ndarray:
    """Per-row SHAP contributions for the positive (phantom) class."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = bundle.explainer.shap_values(_matrix(frame), check_additivity=False)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    array = np.asarray(values)
    if array.ndim == 3:
        array = array[:, :, 1]
    return np.asarray(array, dtype="float64")


def _format_reason(feature: str, row: Mapping[str, Any]) -> str:
    """Human-readable explanation matching the highest positive SHAP feature."""
    days = float(row.get("days_since_last_pick", 0.0))
    zero_prob = float(row.get("zero_sale_prob", 1.0))
    inf24 = int(row.get("inf_count_24h", 0))
    inf72 = int(row.get("inf_count_72h", 0))
    ratio = float(row.get("pick_fulfillment_ratio_7d", 1.0))
    audit_age = int(row.get("days_since_last_audit", 0))
    neighbor = float(row.get("neighbor_confusion_score", 0.0))
    book_ratio = float(row.get("book_stock_ratio", 0.0))
    demand = float(row.get("expected_daily_demand", 0.0))

    if feature in {"zero_sale_prob", "neg_log_survival", "days_since_last_pick"}:
        return f"0 picks in {days:.1f} days (p={zero_prob:.3g})"
    if feature == "inf_count_24h":
        return f"{inf24} INF flags in 24h"
    if feature == "inf_count_72h":
        return f"{inf72} INF flags in 72h"
    if feature == "pick_fulfillment_ratio_7d":
        return f"Chronic short-picking ({ratio:.0%} fulfilled over 7d)"
    if feature == "days_since_last_audit":
        return f"No audit in {audit_age} days"
    if feature == "neighbor_confusion_score":
        if neighbor >= 0.6:
            return "High neighbor confusion risk"
        return f"Neighbor confusion risk ({neighbor:.2f})"
    if feature == "book_stock_ratio":
        return f"High book-stock ratio ({book_ratio:.2f}) masking buried stock"
    if feature == "expected_daily_demand":
        return f"High-velocity SKU ({demand:.1f}/day) with no picks"
    return "Elevated composite phantom signal"


def build_reasons(bundle: DetectorBundle, frame: pd.DataFrame, contributions: np.ndarray) -> list[str]:
    """Pick the highest positive SHAP feature per row and render it as text."""
    if contributions.size == 0:
        return ["No signal"] * len(frame)
    columns = bundle.feature_columns
    top_index = np.argmax(contributions, axis=1)
    top_value = contributions[np.arange(len(frame)), top_index]
    records = frame[columns].to_dict(orient="records")
    reasons: list[str] = []
    for idx, record in enumerate(records):
        if top_value[idx] <= 0:
            reasons.append("Elevated composite phantom signal")
            continue
        reasons.append(_format_reason(columns[int(top_index[idx])], record))
    return reasons


def fit_isolation_forest(train: pd.DataFrame, config: Mapping[str, Any]) -> IsolationForest:
    """Unsupervised baseline fitted on normal operational distributions."""
    params = config.get("isolation_forest", {}) or {}
    seed = int(setting(config, "phantom_detection", "random_seed", default=42))
    model = IsolationForest(
        n_estimators=int(params.get("n_estimators", 200)),
        contamination=params.get("contamination", "auto"),
        max_samples=params.get("max_samples", "auto"),
        random_state=seed,
        n_jobs=int(params.get("n_jobs", 1)),
    )
    model.fit(_matrix(train))
    return model


def isolation_risk_scores(model: IsolationForest, frame: pd.DataFrame) -> np.ndarray:
    """Map Isolation Forest anomaly scores onto a comparable ``[0, 1]`` risk."""
    raw = -model.score_samples(_matrix(frame))
    low = float(np.min(raw))
    high = float(np.max(raw))
    if high - low < 1e-12:  # pragma: no cover - degenerate
        scaled = np.zeros_like(raw)
    else:
        scaled = (raw - low) / (high - low)
    return np.clip(np.round(scaled, 6), EPSILON, 1.0 - EPSILON)


def run_detector(
    config: Mapping[str, Any],
    paths: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Train both models, score every bin-day and persist the risk contracts."""
    paths = paths or build_paths(config)
    processed_dir = ensure_directory(paths["processed_dir"])
    output_dir = ensure_directory(paths["output_dir"])
    targets = {
        "phantom_risk": output_dir / "phantom_risk.parquet",
        "model_scores": processed_dir / "bin_model_scores.parquet",
        "shap_values": processed_dir / "bin_shap_values.parquet",
    }
    if not force and all(path.exists() for path in targets.values()):
        return targets

    features = pd.read_parquet(processed_dir / "bin_audit_features.parquet")
    splits = chronological_splits(features, config)
    bundle = train_detector(splits["train"], splits["calibration"], config)

    scored = features.copy()
    scored["phantom_risk_score"] = predict_probability(bundle, scored)
    contributions = shap_matrix(bundle, scored)
    scored["top_reason"] = build_reasons(bundle, scored, contributions)

    threshold = float(setting(config, "phantom_detection", "audit_hold_threshold", default=0.85))
    scored["flag_audit_hold"] = scored["phantom_risk_score"] >= threshold

    isolation = fit_isolation_forest(splits["train"], config)
    scored["iso_risk_score"] = isolation_risk_scores(isolation, scored)

    risk = scored[RISK_COLUMNS].sort_values(
        ["date", "store_id", "bin_id"], kind="mergesort"
    ).reset_index(drop=True)
    risk["date"] = pd.to_datetime(risk["date"])
    risk["book_stock"] = risk["book_stock"].astype("int64")
    risk["inf_count_24h"] = risk["inf_count_24h"].astype("int64")
    risk["flag_audit_hold"] = risk["flag_audit_hold"].astype(bool)
    risk.to_parquet(targets["phantom_risk"], index=False)

    scored["lgbm_risk_score"] = scored["phantom_risk_score"]
    scores = scored[SCORE_COLUMNS].sort_values(
        ["date", "store_id", "bin_id"], kind="mergesort"
    ).reset_index(drop=True)
    scores["date"] = pd.to_datetime(scores["date"])
    scores.to_parquet(targets["model_scores"], index=False)

    shap_frame = scored[["date", "store_id", "bin_id", "sku_id"]].copy()
    for j, column in enumerate(bundle.feature_columns):
        shap_frame[f"shap_{column}"] = np.round(contributions[:, j], 6)
    shap_frame["date"] = pd.to_datetime(shap_frame["date"])
    shap_frame.sort_values(["date", "store_id", "bin_id"], kind="mergesort").reset_index(drop=True).to_parquet(
        targets["shap_values"], index=False
    )

    return targets


def average_precision(features: pd.DataFrame, scores: np.ndarray) -> float:
    """PR-AUC (average precision) for the phantom class."""
    labels = features["is_phantom"].to_numpy(dtype=int)
    if len(np.unique(labels)) < 2:
        return float(labels.mean())
    return float(average_precision_score(labels, scores))
