import csv
import json
from pathlib import Path

import pytest

from src.virtual_5g_experiments import (
    align_kpi_files,
    align_kpi_records,
    audit_time_alignment,
    create_experiment,
    evaluate_virtual_lab_file,
    evaluate_virtual_lab_records,
    finish_experiment,
    load_experiments,
    recover_stale_active_experiment,
    resolve_scenario_parameters,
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
        "phy_metrics_available": True,
        "pusch_snr_db": 15.0,
        "ue_sinr_db": 18.0,
        "ue_rsrp_dbm": -80.0,
        "cqi": 12.0,
        "dl_mcs": 18.0,
        "ul_mcs": 15.0,
        "dl_bler": 0.01,
        "ul_bler": 0.01,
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
    assert report["detector"] == "virtual_lab_transparent_rules_v2_phy"
    assert report["agent_interpretation"]["confidence"] == 0.75
    assert "commercial-network" in report["agent_interpretation"]["boundary"]
    assert all("prediction_is_anomaly" in row for row in detected)


def test_no_positive_predictions_report_zero_f1_not_missing_evidence() -> None:
    experiments = [
        _experiment(
            "normal",
            "2026-07-19T00:00:00+00:00",
            "2026-07-19T00:00:40+00:00",
            "normal-1",
        ),
        _experiment(
            "high_noise",
            "2026-07-19T00:01:00+00:00",
            "2026-07-19T00:01:30+00:00",
            "fault-1",
        ),
    ]
    rows = [
        _kpi("2026-07-19T00:00:05+00:00"),
        _kpi("2026-07-19T00:00:15+00:00"),
        _kpi("2026-07-19T00:00:25+00:00"),
        _kpi("2026-07-19T00:00:35+00:00"),
        _kpi("2026-07-19T00:01:10+00:00"),
        _kpi("2026-07-19T00:01:20+00:00"),
    ]
    aligned = align_kpi_records(rows, experiments, transition_guard_seconds=1)

    report, _detected = evaluate_virtual_lab_records(aligned)

    assert report["class_coverage"] == {"normal": True, "fault": True}
    assert report["metrics"]["precision"] is None
    assert report["metrics"]["recall"] == 0.0
    assert report["metrics"]["f1"] == 0.0
    assert "区分能力" in report["agent_interpretation"]["conclusion"]


def test_phy_drop_is_detected_from_normal_only_calibration() -> None:
    experiments = [
        _experiment(
            "normal",
            "2026-07-19T00:00:00+00:00",
            "2026-07-19T00:00:40+00:00",
            "normal-1",
        ),
        _experiment(
            "high_noise",
            "2026-07-19T00:01:00+00:00",
            "2026-07-19T00:01:30+00:00",
            "fault-1",
        ),
    ]
    rows = [
        _kpi("2026-07-19T00:00:05+00:00", pusch_snr_db=16.0),
        _kpi("2026-07-19T00:00:15+00:00", pusch_snr_db=15.5),
        _kpi("2026-07-19T00:00:25+00:00", pusch_snr_db=15.0),
        _kpi("2026-07-19T00:01:10+00:00", pusch_snr_db=5.0, ul_bler=0.4),
    ]
    aligned = align_kpi_records(rows, experiments, transition_guard_seconds=1)

    report, detected = evaluate_virtual_lab_records(aligned)

    assert report["confusion_matrix"]["tp"] == 1
    assert report["metrics"]["recall"] == 1.0
    fault = next(
        row for row in detected if row["ground_truth_label"] == "high_noise"
    )
    reasons = json.loads(fault["prediction_reasons"])
    assert any("PUSCH SNR" in reason for reason in reasons)
    assert any("BLER" in reason for reason in reasons)


def test_file_alignment_and_evaluation_are_reproducible(tmp_path: Path) -> None:
    kpi_path = tmp_path / "kpi.csv"
    manifest_path = tmp_path / "experiments.jsonl"
    labeled_path = tmp_path / "labeled.csv"
    predictions_path = tmp_path / "predictions.csv"
    report_path = tmp_path / "report.json"
    alignment_report_path = tmp_path / "alignment.json"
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
        alignment_report_path=alignment_report_path,
        transition_guard_seconds=3,
    )
    report = evaluate_virtual_lab_file(
        labeled_path,
        prediction_path=predictions_path,
        report_path=report_path,
        alignment_report_path=alignment_report_path,
    )

    assert len(aligned) == 3
    assert report["metrics"]["f1"] == 1.0
    assert predictions_path.exists()
    assert report["alignment_quality"]["quality_status"] == "ok"
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        create_experiment("invented_fault")


def test_severity_profiles_and_campaign_metadata_are_preserved() -> None:
    parameters = resolve_scenario_parameters("weak_coverage", "high")
    experiment = create_experiment(
        "weak_coverage",
        parameters=parameters,
        campaign_id="campaign-test",
        repetition=2,
        severity="high",
        started_at="2026-07-19T00:00:00+00:00",
        experiment_id="severity-test",
    )
    completed = {
        **experiment,
        "ended_at": "2026-07-19T00:00:20+00:00",
        "status": "completed",
    }
    aligned = align_kpi_records(
        [_kpi("2026-07-19T00:00:10+00:00")],
        [completed],
        transition_guard_seconds=1,
    )

    assert parameters == {
        "dl_attenuation_db": 12.0,
        "ul_attenuation_db": 12.0,
        "noise_amplitude": 0.04,
    }
    assert aligned[0]["campaign_id"] == "campaign-test"
    assert aligned[0]["experiment_repetition"] == 2
    assert aligned[0]["fault_severity"] == "high"


def test_incomplete_and_overlapping_intervals_cannot_create_labels() -> None:
    first = _experiment(
        "normal",
        "2026-07-19T00:00:00+00:00",
        "2026-07-19T00:00:20+00:00",
        "normal-1",
    )
    second = _experiment(
        "weak_coverage",
        "2026-07-19T00:00:10+00:00",
        "2026-07-19T00:00:30+00:00",
        "fault-1",
    )
    interrupted = {
        **_experiment(
            "high_noise",
            "2026-07-19T00:01:00+00:00",
            "2026-07-19T00:01:20+00:00",
            "fault-2",
        ),
        "status": "memory_guard_stop",
    }
    rows = [
        _kpi("2026-07-19T00:00:05+00:00"),
        _kpi("2026-07-19T00:00:15+00:00"),
        _kpi("2026-07-19T00:01:10+00:00"),
    ]

    aligned = align_kpi_records(rows, [first, second, interrupted], transition_guard_seconds=1)
    audit = audit_time_alignment(rows, [first, second, interrupted], transition_guard_seconds=1)

    assert [row["timestamp"] for row in aligned] == ["2026-07-19T00:00:05+00:00"]
    assert audit["quality_status"] == "error"
    assert audit["overlapping_interval_pairs"] == 1
    assert audit["ambiguous_interval_rows"] == 1
    assert audit["excluded_incomplete_experiments"] == 1


def test_stale_active_experiment_is_recovered_as_failed(tmp_path: Path) -> None:
    active_path = tmp_path / "active.json"
    log_path = tmp_path / "experiments.jsonl"
    experiment = create_experiment(
        "normal",
        started_at="2026-07-19T00:00:00+00:00",
        experiment_id="stale-1",
    )
    active_path.write_text(json.dumps(experiment), encoding="utf-8")

    recovered = recover_stale_active_experiment(
        active_path=active_path,
        log_path=log_path,
    )

    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["recovery_reason"] == "stale_active_experiment_recovered"
    assert not active_path.exists()
    assert load_experiments(log_path)[0]["experiment_id"] == "stale-1"


def test_repeated_run_statistics_and_confidence_intervals_are_reported() -> None:
    experiments = []
    rows = []
    for repetition, minute in ((1, 0), (2, 1)):
        normal = create_experiment(
            "normal",
            campaign_id="campaign-stats",
            repetition=repetition,
            severity="baseline",
            started_at=f"2026-07-19T00:0{minute}:00+00:00",
            experiment_id=f"normal-{repetition}",
        )
        normal = {
            **normal,
            "ended_at": f"2026-07-19T00:0{minute}:30+00:00",
            "status": "completed",
        }
        fault = create_experiment(
            "wideband_interference",
            campaign_id="campaign-stats",
            repetition=repetition,
            severity="high",
            started_at=f"2026-07-19T00:0{minute + 2}:00+00:00",
            experiment_id=f"fault-{repetition}",
        )
        fault = {
            **fault,
            "ended_at": f"2026-07-19T00:0{minute + 2}:30+00:00",
            "status": "completed",
        }
        experiments.extend([normal, fault])
        rows.extend(
            [
                _kpi(f"2026-07-19T00:0{minute}:10+00:00"),
                _kpi(f"2026-07-19T00:0{minute}:20+00:00"),
                _kpi(
                    f"2026-07-19T00:0{minute + 2}:10+00:00",
                    gateway_ping_loss_pct=50.0,
                ),
            ]
        )
    aligned = align_kpi_records(rows, experiments, transition_guard_seconds=1)
    report, _detected = evaluate_virtual_lab_records(aligned)

    severity = report["per_severity"]["wideband_interference:high"]
    assert severity["experiment_runs"] == 2
    assert severity["run_detection_rate_mean"] == 1.0
    assert severity["run_detection_rate_stdev"] == 0.0
    assert severity["pooled_detection_rate_wilson_95"] is not None
    assert report["campaign_summary"]["campaign_count"] == 1
    assert report["metric_confidence_intervals_95"]["recall_wilson"] is not None
