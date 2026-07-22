import numpy as np

from src.probability_calibration import (
    apply_sigmoid_calibrator,
    calibration_deployment_decision,
    calibration_metrics,
    fit_sigmoid_calibrator,
)


def test_sigmoid_calibrator_maps_scores_to_bounded_better_calibrated_values() -> None:
    rng = np.random.default_rng(42)
    scores = rng.uniform(0.02, 0.98, size=5000)
    logits = np.log(scores / (1.0 - scores))
    true_probability = 1.0 / (1.0 + np.exp(-(2.4 * logits - 0.8)))
    labels = rng.binomial(1, true_probability)

    profile = fit_sigmoid_calibrator(scores, labels)
    calibrated = apply_sigmoid_calibrator(scores, profile)
    raw_metrics = calibration_metrics(labels, scores)
    calibrated_metrics = calibration_metrics(labels, calibrated)

    assert profile["method"] == "platt_sigmoid_on_logit_score"
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    assert calibrated_metrics["brier_score"] < raw_metrics["brier_score"]
    assert (
        calibrated_metrics["expected_calibration_error_10bin"]
        < raw_metrics["expected_calibration_error_10bin"]
    )


def test_calibration_deployment_gate_rejects_worse_run_balanced_metrics() -> None:
    decision = calibration_deployment_decision(
        {"brier_score": 0.04, "expected_calibration_error_10bin": 0.02},
        {"brier_score": 0.05, "expected_calibration_error_10bin": 0.03},
    )

    assert decision["deployment_status"] == "rejected"
    assert decision["improvement_positive_is_better"]["brier_score"] < 0
