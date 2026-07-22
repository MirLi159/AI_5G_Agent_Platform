from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_B1_CALIBRATION_PATH = (
    PROJECT_ROOT / "models" / "model_b1_probability_calibration.json"
)
MODEL_B1_CALIBRATION_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "model_b1_probability_calibration.json"
)


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def apply_sigmoid_calibrator(
    scores: np.ndarray | list[float], profile: dict[str, Any]
) -> np.ndarray:
    transformed = _logit(np.asarray(scores, dtype=float))
    linear = float(profile["coefficient"]) * transformed + float(
        profile["intercept"]
    )
    return 1.0 / (1.0 + np.exp(-np.clip(linear, -40.0, 40.0)))


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
    sample_weight: np.ndarray | None = None,
) -> float:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    weights = (
        np.ones(len(labels), dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    edges = np.linspace(0.0, 1.0, bins + 1)
    indexes = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    total_weight = max(float(weights.sum()), 1e-12)
    error = 0.0
    for index in range(bins):
        selected = indexes == index
        if not selected.any():
            continue
        bin_weights = weights[selected]
        confidence = float(np.average(probabilities[selected], weights=bin_weights))
        prevalence = float(np.average(labels[selected], weights=bin_weights))
        error += float(bin_weights.sum()) / total_weight * abs(confidence - prevalence)
    return error


def calibration_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "rows": int(len(labels)),
        "prevalence": float(
            np.average(labels, weights=sample_weight)
            if sample_weight is not None
            else labels.mean()
        ),
        "mean_probability": float(
            np.average(probabilities, weights=sample_weight)
            if sample_weight is not None
            else probabilities.mean()
        ),
        "brier_score": float(
            brier_score_loss(labels, probabilities, sample_weight=sample_weight)
        ),
        "log_loss": float(log_loss(labels, probabilities, sample_weight=sample_weight)),
        "expected_calibration_error_10bin": expected_calibration_error(
            labels, probabilities, sample_weight=sample_weight
        ),
        "roc_auc": float(
            roc_auc_score(labels, probabilities, sample_weight=sample_weight)
        ),
    }


def fit_sigmoid_calibrator(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(scores) != len(labels) or len(scores) < 100:
        raise ValueError("Probability calibration requires at least 100 aligned rows")
    if len(np.unique(labels)) != 2:
        raise ValueError("Probability calibration requires both binary classes")
    model = LogisticRegression(random_state=42, solver="lbfgs", max_iter=500)
    model.fit(_logit(scores).reshape(-1, 1), labels, sample_weight=sample_weight)
    return {
        "method": "platt_sigmoid_on_logit_score",
        "coefficient": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
        "calibration_rows": int(len(labels)),
        "positive_rows": int(labels.sum()),
        "negative_rows": int((labels == 0).sum()),
    }


def _run_balanced_weights(run_ids: pd.Series) -> np.ndarray:
    counts = run_ids.astype(str).value_counts()
    weights = run_ids.astype(str).map(lambda value: 1.0 / counts[value]).to_numpy()
    return weights * (len(weights) / weights.sum())


def load_model_b1_calibration(
    path: Path = MODEL_B1_CALIBRATION_PATH,
    *,
    accepted_only: bool = True,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    profile = json.loads(path.read_text(encoding="utf-8"))
    if accepted_only and profile.get("deployment_status") != "accepted":
        return None
    return profile


def calibration_deployment_decision(
    raw_metrics: dict[str, float],
    calibrated_metrics: dict[str, float],
) -> dict[str, Any]:
    changes = {
        metric: float(raw_metrics[metric] - calibrated_metrics[metric])
        for metric in ("brier_score", "expected_calibration_error_10bin")
    }
    accepted = all(value >= 0.0 for value in changes.values())
    return {
        "deployment_status": "accepted" if accepted else "rejected",
        "acceptance_rule": (
            "Frozen-test run-balanced Brier score and 10-bin ECE must both not worsen."
        ),
        "improvement_positive_is_better": changes,
        "reason": (
            "The fixed calibrator passed both run-balanced probability-quality gates."
            if accepted
            else "The fixed calibrator worsened at least one run-balanced probability-quality metric and is retained for audit only."
        ),
    }


def calibrate_model_b1_probability(
    dataset_root: str | Path | None = None,
    *,
    output_path: Path = MODEL_B1_CALIBRATION_PATH,
    report_path: Path = MODEL_B1_CALIBRATION_REPORT_PATH,
) -> dict[str, Any]:
    import joblib

    from src.model_b1 import (
        EVALUATION_MODEL_PATH,
        PREDICTIONS_PATH,
        SUMMARY_PATH,
        score_model_b1_frame,
    )
    from src.spotlight_full_adapter import (
        discover_spotlight_runs,
        prepare_spotlight_run,
    )

    training_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    validation_run_ids = set(training_summary["validation_run_ids"])
    selected_runs = [
        run
        for run in discover_spotlight_runs(dataset_root)
        if run["run_id"] in validation_run_ids
    ]
    if {run["run_id"] for run in selected_runs} != validation_run_ids:
        raise ValueError("Could not reconstruct every Model B1 validation run")

    validation = pd.concat(
        [prepare_spotlight_run(run)[0] for run in selected_runs],
        ignore_index=True,
        sort=False,
    ).sort_values(["run_id", "timestamp"])
    evaluation_bundle = joblib.load(EVALUATION_MODEL_PATH)
    scored_validation = score_model_b1_frame(validation, evaluation_bundle)
    validation_labels = scored_validation["label"].to_numpy(dtype=int)
    validation_scores = scored_validation["ml_anomaly_score"].to_numpy(dtype=float)
    validation_weights = _run_balanced_weights(scored_validation["run_id"])
    profile = fit_sigmoid_calibrator(
        validation_scores,
        validation_labels,
        sample_weight=validation_weights,
    )
    calibrated_validation = apply_sigmoid_calibrator(validation_scores, profile)

    frozen_test = pd.read_csv(PREDICTIONS_PATH, low_memory=False)
    test_labels = frozen_test["label"].to_numpy(dtype=int)
    test_scores = frozen_test["ml_anomaly_score"].to_numpy(dtype=float)
    test_weights = _run_balanced_weights(frozen_test["run_id"])
    calibrated_test = apply_sigmoid_calibrator(test_scores, profile)

    frozen_test_raw_run_balanced = calibration_metrics(
        test_labels, test_scores, sample_weight=test_weights
    )
    frozen_test_calibrated_run_balanced = calibration_metrics(
        test_labels, calibrated_test, sample_weight=test_weights
    )
    profile.update(
        {
            "model_key": "model_b1",
            "status": "calibrated_on_run_disjoint_validation_testbed_labels",
            "output_semantics": "SpotLight physical-testbed anomaly probability",
            "validation_run_ids": sorted(validation_run_ids),
            "test_run_ids": sorted(frozen_test["run_id"].astype(str).unique()),
            "selection_policy": (
                "The sigmoid method was fixed before frozen-test evaluation; test "
                "labels did not fit the calibrator."
            ),
            "validation_metrics": {
                "raw_run_balanced": calibration_metrics(
                    validation_labels,
                    validation_scores,
                    sample_weight=validation_weights,
                ),
                "calibrated_run_balanced": calibration_metrics(
                    validation_labels,
                    calibrated_validation,
                    sample_weight=validation_weights,
                ),
            },
            "frozen_test_metrics": {
                "raw_row_level": calibration_metrics(test_labels, test_scores),
                "calibrated_row_level": calibration_metrics(
                    test_labels, calibrated_test
                ),
                "raw_run_balanced": calibration_metrics(
                    test_labels, test_scores, sample_weight=test_weights
                ),
                "calibrated_run_balanced": calibration_metrics(
                    test_labels, calibrated_test, sample_weight=test_weights
                ),
            },
            "scientific_boundary": (
                "This calibration is valid only for the labelled SpotLight physical "
                "testbed distribution. It is not calibrated for commercial-network "
                "fault probability, Model A, SHIELD, or camera incidents."
            ),
        }
    )
    profile.update(
        calibration_deployment_decision(
            frozen_test_raw_run_balanced,
            frozen_test_calibrated_run_balanced,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(profile, ensure_ascii=False, indent=2)
    output_path.write_text(payload, encoding="utf-8")
    report_path.write_text(payload, encoding="utf-8")
    return profile
