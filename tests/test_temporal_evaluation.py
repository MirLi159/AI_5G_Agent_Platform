import numpy as np
import pandas as pd

from src.temporal_evaluation import apply_k_of_n, event_metrics, event_summary


def test_k_of_n_does_not_cross_run_boundaries() -> None:
    flags = np.array([1, 1, 0, 1, 1], dtype=np.int8)
    groups = np.array(["a", "a", "a", "b", "b"])

    result = apply_k_of_n(flags, groups, window=3, required=2)

    assert result.tolist() == [0, 1, 1, 0, 1]


def test_event_metrics_report_matches_false_alarms_and_delay() -> None:
    frame = pd.DataFrame(
        {
            "run_id": ["a"] * 8,
            "timestamp": pd.date_range("2024-01-01", periods=8, freq="1s"),
            "label": [0, 1, 1, 1, 0, 0, 0, 0],
            "ml_is_anomaly": [0, 0, 1, 1, 0, 1, 1, 0],
        }
    )

    metrics = event_metrics(frame)

    assert metrics["true_events"] == 1
    assert metrics["predicted_events"] == 2
    assert metrics["matched_true_events"] == 1
    assert metrics["false_alarm_events"] == 1
    assert metrics["event_precision"] == 0.5
    assert metrics["event_recall"] == 1.0
    assert metrics["median_detection_delay_seconds"] == 1.0


def test_event_summary_groups_consecutive_flags() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=6, freq="1s"),
            "ml_is_anomaly": [0, 1, 1, 0, 1, 0],
        }
    )

    summary = event_summary(frame)

    assert summary["event_count"] == 2
    assert summary["maximum_event_duration_seconds"] == 1.0
