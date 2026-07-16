from datetime import datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from src.database import get_model_a_review, list_model_a_reviews, save_model_a_review
from src.model_a_review import (
    build_evaluation_queue,
    compute_review_metrics,
    export_model_a_reviews,
    make_candidate_id,
    review_from_candidate,
)


def _candidate(**overrides) -> dict:
    candidate = {
        "base_station": "Site 101",
        "sector": 2,
        "timestamp": "2025-11-17 19:30:00",
        "ml_is_anomaly": 1,
        "ml_anomaly_score": 0.32,
        "candidate_type": "resource_congestion_candidate",
        "queue_type": "priority_candidate",
        "sampling_weight": 1.0,
        "explanation": "测试候选",
    }
    candidate.update(overrides)
    return candidate


def test_candidate_id_is_stable_across_timestamp_representations() -> None:
    first = make_candidate_id("Site 101", 2, "2025-11-17 19:30:00")
    second = make_candidate_id("Site 101", "2", pd.Timestamp("2025-11-17 19:30"))
    assert first == second
    assert first.startswith("MA-")


def test_model_a_review_round_trip_and_correction(tmp_path) -> None:
    database_path = tmp_path / "reviews.db"
    confirmed = review_from_candidate(
        _candidate(),
        review_decision="confirmed_fault",
        confirmed_fault_type="congestion",
        label_source="alarm_record",
        alarm_id="ALM-001",
        evidence_reference="告警系统记录 42",
        review_notes="资源利用率持续过高",
        reviewer="tester",
        reviewed_at=datetime.fromisoformat("2026-07-15T10:00:00+08:00"),
    )
    save_model_a_review(confirmed, database_path)

    restored = get_model_a_review(confirmed.candidate_id, database_path)
    assert restored["ground_truth_label"] == 1
    assert restored["confirmed_fault_type"] == "congestion"
    assert restored["source_snapshot"]["explanation"] == "测试候选"

    corrected = review_from_candidate(
        _candidate(),
        review_decision="false_alarm",
        confirmed_fault_type="congestion",
        label_source="manual_inspection",
        alarm_id=None,
        evidence_reference="现场复核",
        review_notes="未发现故障",
        reviewer="tester",
        reviewed_at=datetime.fromisoformat("2026-07-15T11:00:00+08:00"),
    )
    save_model_a_review(corrected, database_path)
    rows = list_model_a_reviews(path=database_path)
    assert len(rows) == 1
    assert rows[0]["ground_truth_label"] == 0
    assert rows[0]["confirmed_fault_type"] is None

    export_path = export_model_a_reviews(tmp_path / "labels.csv", database_path)
    exported = pd.read_csv(export_path)
    assert exported.loc[0, "candidate_id"] == corrected.candidate_id
    assert exported.loc[0, "ground_truth_label"] == 0


def test_confirmed_fault_requires_fault_type() -> None:
    with pytest.raises(ValidationError, match="confirmed_fault_type"):
        review_from_candidate(
            _candidate(),
            review_decision="confirmed_fault",
            confirmed_fault_type=None,
            label_source="alarm_record",
            alarm_id=None,
            evidence_reference=None,
            review_notes=None,
            reviewer="tester",
        )


def test_review_metrics_use_only_weighted_evaluation_labels() -> None:
    reviews = [
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 1,
            "ground_truth_label": 1,
            "sampling_weight": 5.0,
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 1,
            "ground_truth_label": 0,
            "sampling_weight": 5.0,
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 0,
            "ground_truth_label": 1,
            "sampling_weight": 10.0,
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 0,
            "ground_truth_label": 0,
            "sampling_weight": 10.0,
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 0,
            "ground_truth_label": None,
            "sampling_weight": 10.0,
        },
        {
            "queue_type": "priority_candidate",
            "model_prediction": 1,
            "ground_truth_label": 1,
            "sampling_weight": 999.0,
        },
    ]
    metrics = compute_review_metrics(reviews, min_reviews_per_stratum=1)
    assert metrics["metrics_available"] is True
    assert metrics["raw_confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(0.4)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["uncertain_total"] == 1


def test_partial_evaluation_uses_current_stratum_review_counts() -> None:
    reviews = [
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 1,
            "ground_truth_label": 1,
            "sampling_weight": 2.0,
            "source_snapshot": {"population_stratum_size": 100},
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 1,
            "ground_truth_label": 0,
            "sampling_weight": 2.0,
            "source_snapshot": {"population_stratum_size": 100},
        },
        {
            "queue_type": "evaluation_sample",
            "model_prediction": 0,
            "ground_truth_label": 1,
            "sampling_weight": 18.0,
            "source_snapshot": {"population_stratum_size": 900},
        },
    ]
    metrics = compute_review_metrics(reviews, min_reviews_per_stratum=1)
    assert metrics["weighted_confusion"] == {
        "tp": 50.0,
        "fp": 50.0,
        "tn": 0.0,
        "fn": 900.0,
    }


def test_build_evaluation_queue_samples_both_prediction_strata(tmp_path) -> None:
    rows = []
    for index in range(30):
        prediction = 0 if index < 20 else 1
        rows.append(
            {
                "base_station": f"Site {100 + index}",
                "sector": index % 3 + 1,
                "timestamp": f"2025-11-17 {index % 24:02d}:{(index * 5) % 60:02d}:00",
                "split": "test",
                "ml_anomaly_score": -0.1 if prediction == 0 else 0.2,
                "ml_is_anomaly": prediction,
                "predicted_fault_type": (
                    "normal" if prediction == 0 else "unknown_anomaly"
                ),
            }
        )
    score_path = tmp_path / "scores.csv"
    output_path = tmp_path / "evaluation.csv"
    pd.DataFrame(rows).to_csv(score_path, index=False)

    sample = build_evaluation_queue(
        score_path,
        output_path,
        sample_per_stratum=3,
        seed=7,
        chunksize=7,
        hydrate_features=False,
    )
    assert len(sample) == 6
    assert sample.groupby("model_prediction").size().to_dict() == {0: 3, 1: 3}
    assert sample["candidate_id"].is_unique
    weights = sample.groupby("model_prediction")["sampling_weight"].first().to_dict()
    assert weights[0] == pytest.approx(20 / 3)
    assert weights[1] == pytest.approx(10 / 3)
