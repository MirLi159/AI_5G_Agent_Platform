from src.agent_evidence import assess_diagnostic_evidence
from src.report_generator import create_report


def test_b2_without_labels_stays_provisional_and_capped() -> None:
    summary = {
        "model_key": "model_b2",
        "rows": 100,
        "fused_anomaly_count": 30,
        "fault_counts": {"jamming": 30},
        "has_ground_truth_labels": False,
    }

    assessment = assess_diagnostic_evidence(summary, None)

    assert assessment["diagnostic_status"] == "provisional"
    assert assessment["confidence"] <= 0.5
    assert assessment["ground_truth_status"] == "unavailable"
    assert any("干扰起止时间" in item for item in assessment["missing_evidence"])
    assert assessment["evidence_sources"]


def test_b1_low_confidence_source_abstains_from_root_cause() -> None:
    summary = {
        "model_key": "model_b1",
        "rows": 100,
        "fused_anomaly_count": 20,
        "fault_counts": {"spotlight_anomaly": 20},
        "most_likely_source": None,
        "source_abstention_count": 20,
    }

    assessment = assess_diagnostic_evidence(summary, None)
    report = create_report(summary, None, ["test"], evidence_assessment=assessment)

    assert report.confidence <= 0.45
    assert report.diagnostic_status == "provisional"
    assert any("不能强制给出根因" in item for item in report.contradicting_evidence)


def test_no_detected_fault_returns_insufficient_evidence() -> None:
    summary = {
        "model_key": "model_a",
        "rows": 100,
        "fused_anomaly_count": 0,
        "fault_counts": {},
    }

    assessment = assess_diagnostic_evidence(summary, None)

    assert assessment["diagnostic_status"] == "insufficient_evidence"
