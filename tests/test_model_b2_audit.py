from pathlib import Path

import pandas as pd

import src.model_b2 as model_b2


def test_shield_label_audit_does_not_invent_labels(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "dataset" / "data" / "processed" / "fused_data.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame({"timestep": ["2024-01-01"], "ssRsrp_mean": [-90]}).to_csv(
        source, index=False
    )
    monkeypatch.setattr(model_b2, "LABEL_AUDIT_PATH", tmp_path / "audit.json")
    monkeypatch.setattr(
        model_b2, "LABEL_AUDIT_MARKDOWN_PATH", tmp_path / "audit.md"
    )

    audit = model_b2.audit_model_b2_labels(source)

    assert audit["has_usable_ground_truth_candidate"] is False
    assert "No pseudo-labeling" in audit["label_policy"]


def test_shield_threshold_sensitivity_is_descriptive() -> None:
    scored = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=6, freq="1s"),
            "ml_anomaly_score": [0.1, 0.4, 0.6, 0.7, 0.2, 0.9],
        }
    )

    result = model_b2.build_model_b2_threshold_sensitivity(
        scored, thresholds=[0.5, 0.8]
    )

    assert result["raw_anomaly_windows"].tolist() == [3, 1]
    assert result["operational_anomaly_windows"].tolist() == [1, 0]
    assert "event_count" in result
