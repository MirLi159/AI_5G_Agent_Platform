import csv
import json
from pathlib import Path

import pytest

from src.virtual_5g_experiments import (
    align_kpi_files,
    align_kpi_records,
    create_experiment,
    evaluate_virtual_lab_file,
    evaluate_virtual_lab_records,
    finish_experiment,
    load_experiments,
)


def _experiment(
    scenario: str,
    started_at: str,
    ended_at: str,
    experiment_id: str,
) -> dict:
    experiment = create_experiment(
        scenario,
        started_at=started_at,
        experiment_id=experiment_id,
    )
    return {**experiment, "ended_at": ended_at, "status": "completed"}


def _kpi(timestamp: str, **overrides: object) -> dict:
    row = {
        "timestamp": timestamp,
        "quality_score": 100,
        "running_container_count": 14,
        "expected_container_count": 14,
        "gnb_log_connected": True,
        "ue_log_registered": True,
        "ue_log_pdu_session": True,
        "gateway_ping_loss_pct": 0.0,
        "gateway_ping_average_ms": 1.0,
    }
    row.update(overrides)
    return row


def test_experiment_manifest_keeps_virtual_ground_truth_boundary(tmp_path: Path) -> None:
    experiment = create_experiment(
        "weak_coverage",
        started_at="2026-07-19T00:00:00+00:00",
        experiment_id="exp-test",
    )
    log_path = tmp_path / "experiments.jsonl"
    active_path = tmp_path / "active.json"

    completed = finish_experiment(
        experiment,
        ended_at="2026-07-19T00:01:00+00:00",
        log_path=log_path,
        active_path=active_path,
    )
    loaded = load_experiments(log_path)

    assert completed["is_fault"] is True
    assert completed["parameters"]["dl_attenuation_db"] == 8.0
    assert loaded == [completed]
    assert "not a commercial network alarm" in completed["scientific_scope"]


def test_alignment_applies_guard_and_never_labels_uncontrolled_time() -> None:
    experiments = [
        _experiment(
            "normal",
            "2026-07-19T00:00:00+00:00",
            "2026-07-19T00:00:20+00:00",
            "normal-1",
        )
    ]
    rows = [
        _kpi("2026-07-18T23:59:59+00:00"),
        _kpi("2026-07-19T00:00:01+00:00"),
        _kpi("2026-07-19T00:00:05+00:00"),
        _kpi("2026-07-19T00:00:19+00:00"),
        _kpi("2026-07-19T00:00:21+00:00"),
    ]

    aligned = align_kpi_records(rows, experiments, transition_guard_seconds=3)

    assert len(aligned) == 3
    assert [row["label_eligible"] for row in aligned] == [False, True, False]
    assert {row["ground_truth_label"] for row in aligned} == {"normal"}


def test_transparent_detector_reports_perfect_controlled_example() -> None:
    experiments = [
        _experiment(
            "normal",
            "2026-07-19T00:00:00+00:00",
            "2026-07-19T00:00:30+00:00",
            "normal-1",
        ),
        _experiment(
            "wideband_interference",
            "2026-07-19T00:01:00+00:00",
            "2026-07-19T00:01:30+00:00",
            "fault-1",
        ),
    ]
    rows = [
        _kpi("2026-07-19T00:00:10+00:00"),
        _kpi("2026-07-19T00:00:20+00:00"),
        _kpi("2026-07-19T00:01:10+00:00", gateway_ping_loss_pct=50.0),
        _kpi("2026-07-19T00:01:20+00:00", ue_log_pdu_session=False),
    ]
    aligned = align_kpi_records(rows, experiments, transition_guard_seconds=3)

    report, detected = evaluate_virtual_lab_records(aligned)

    assert report["confusion_matrix"] == {"tp": 2, "fp": 0, "fn": 0, "tn": 1}
    assert report["calibration_samples"] == 1
    assert report["metrics"]["precision"] == 1.0
    assert report["metrics"]["recall"] == 1.0
    assert report["metrics"]["f1"] == 1.0
    assert report["detector"] == "virtual_lab_transparent_rules_v1"
    assert report["agent_interpretation"]["confidence"] == 0.75
    assert "commercial-network" in report["agent_interpretation"]["boundary"]
    assert all("prediction_is_anomaly" in row for row in detected)


def test_file_alignment_and_evaluation_are_reproducible(tmp_path: Path) -> None:
    kpi_path = tmp_path / "kpi.csv"
    manifest_path = tmp_path / "experiments.jsonl"
    labeled_path = tmp_path / "labeled.csv"
    predictions_path = tmp_path / "predictions.csv"
    report_path = tmp_path / "report.json"
    experiments = [
        _experiment(
            "normal",
            "2026-07-19T00:00:00+00:00",
            "2026-07-19T00:00:30+00:00",
            "normal-1",
        ),
        _experiment(
            "weak_coverage",
            "2026-07-19T00:01:00+00:00",
            "2026-07-19T00:01:30+00:00",
            "fault-1",
        ),
    ]
    with kpi_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_kpi("").keys()))
        writer.writeheader()
        writer.writerow(_kpi("2026-07-19T00:00:10+00:00"))
        writer.writerow(_kpi("2026-07-19T00:00:20+00:00"))
        writer.writerow(_kpi("2026-07-19T00:01:10+00:00", quality_score=40))
    manifest_path.write_text(
        "\n".join(json.dumps(item) for item in experiments) + "\n",
        encoding="utf-8",
    )

    aligned = align_kpi_files(
        kpi_path,
        experiment_path=manifest_path,
        output_path=labeled_path,
        transition_guard_seconds=3,
    )
    report = evaluate_virtual_lab_file(
        labeled_path,
        prediction_path=predictions_path,
        report_path=report_path,
    )

    assert len(aligned) == 3
    assert report["metrics"]["f1"] == 1.0
    assert predictions_path.exists()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        create_experiment("invented_fault")
