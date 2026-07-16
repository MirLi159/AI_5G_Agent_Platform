import json

import numpy as np
import pandas as pd
import pytest

from src.live_pm_adapter import MODEL_FEATURES
from src.model_a_validation import (
    DRIFT_PATH,
    REVIEW_QUEUE_PATH,
    VALIDATION_SUMMARY_PATH,
    drift_level,
    population_stability_index,
)


def _require_validation_artifacts() -> None:
    missing = [
        str(path)
        for path in [VALIDATION_SUMMARY_PATH, DRIFT_PATH, REVIEW_QUEUE_PATH]
        if not path.exists()
    ]
    if missing:
        pytest.skip("Model A validation artifacts are missing: " + ", ".join(missing))


def test_population_stability_index_detects_distribution_shift() -> None:
    reference = np.linspace(0, 100, 10_000)
    assert population_stability_index(reference, reference.copy()) == pytest.approx(0.0)
    shifted = reference + 40
    psi = population_stability_index(reference, shifted)
    assert psi >= 0.25
    assert drift_level(psi) == "significant"


def test_validation_summary_preserves_scientific_boundary() -> None:
    _require_validation_artifacts()
    summary = json.loads(VALIDATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["aggregation"]["total_rows"] > 2_000_000
    assert summary["aggregation"]["total_anomalies"] == 54_192
    assert summary["review_queue"]["confirmed_labels_available"] is False
    assert "not ground-truth" in summary["scientific_boundary"]


def test_drift_report_covers_every_model_feature_and_split() -> None:
    _require_validation_artifacts()
    drift = pd.read_csv(DRIFT_PATH)
    assert len(drift) == len(MODEL_FEATURES) * 2
    assert set(drift["feature"]) == set(MODEL_FEATURES)
    assert set(drift["comparison_split"]) == {"validation", "test"}
    assert set(drift["drift_level"]).issubset(
        {"stable", "moderate", "significant", "insufficient_data"}
    )


def test_review_queue_is_explained_and_waiting_for_external_labels() -> None:
    _require_validation_artifacts()
    review = pd.read_csv(REVIEW_QUEUE_PATH)
    assert len(review) == 100
    assert review["explanation"].str.len().gt(20).all()
    assert review["candidate_type"].nunique() >= 4
    assert review["review_status"].eq("pending_external_validation").all()
    assert review["confirmed_label"].isna().all()
    assert review["confirmed_fault_type"].isna().all()
