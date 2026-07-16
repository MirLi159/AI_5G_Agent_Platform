import json
from pathlib import Path

import pandas as pd
import pytest

from src.kpi_analysis import analyze_kpi_file
from src.model_a import MODEL_PATH as MODEL_A_PATH
from src.model_b1 import MODEL_PATH as MODEL_B1_PATH
from src.model_b2 import MODEL_PATH as MODEL_B2_PATH
from src.model_router import detect_model_from_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "model_a": PROJECT_ROOT / "data" / "processed" / "live_pm_ui_sample.csv",
    "model_b1": PROJECT_ROOT / "data" / "processed" / "spotlight_ui_sample.csv",
    "model_b2": PROJECT_ROOT / "data" / "processed" / "shield_ui_sample.csv",
}


def _require_real_artifacts() -> None:
    required = [*SAMPLES.values(), MODEL_A_PATH, MODEL_B1_PATH, MODEL_B2_PATH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        pytest.skip("Real-data artifacts are not prepared: " + ", ".join(missing))


@pytest.mark.parametrize("expected_model,path", SAMPLES.items())
def test_schema_router_selects_expected_model(
    expected_model: str, path: Path
) -> None:
    _require_real_artifacts()
    assert detect_model_from_file(path) == expected_model


@pytest.mark.parametrize("expected_model,path", SAMPLES.items())
def test_real_model_scoring_contract(expected_model: str, path: Path) -> None:
    _require_real_artifacts()
    summary, result = analyze_kpi_file(path)
    assert summary["model_key"] == expected_model
    assert summary["rows"] == len(result) > 0
    assert 0 <= summary["ml_anomaly_count"] <= summary["rows"]
    assert 0 <= summary["ml_anomaly_rate"] <= 1
    assert result["ml_anomaly_score"].notna().all()
    assert set(result["ml_is_anomaly"].unique()).issubset({0, 1})
    assert 0 <= summary["risk_score"] <= 100


def test_model_a_full_report_uses_unlabeled_commercial_data() -> None:
    _require_real_artifacts()
    report_path = PROJECT_ROOT / "reports" / "model_a_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["training_rows"] == 100_000
    assert sum(item["rows"] for item in report["split_results"].values()) > 2_000_000
    assert report["has_ground_truth_labels"] is False
    assert "F1" in report["scientific_note"]


def test_model_b1_report_has_cross_run_binary_evaluation() -> None:
    _require_real_artifacts()
    report_path = PROJECT_ROOT / "reports" / "model_b1_spotlight_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["split_policy"].startswith("whole experiment runs")
    assert set(report["train_run_ids"]).isdisjoint(report["test_run_ids"])
    assert 0 <= report["metrics"]["f1"] <= 1
    assert 0 <= report["metrics"]["roc_auc"] <= 1
    scenarios = {item["scenario"] for item in report["scenario_metrics"]}
    assert {"overall", "platform", "radio", "network", "mixed"} <= scenarios
    quality = report["data_quality_report"]
    assert quality["runs"] == 73
    assert quality["anomaly_runs"] == 16
    assert quality["baseline_runs"] == 57
    assert quality["binary_run_overlap"] == []


def test_model_b2_report_does_not_invent_labels() -> None:
    _require_real_artifacts()
    report_path = PROJECT_ROOT / "reports" / "model_b2_shield_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["rows"] == 649
    assert report["has_ground_truth_labels"] is False
    assert report["model_origin"].startswith("official pretrained")
    assert "cannot independently produce Accuracy/F1" in report["data_quality_report"][
        "limitation"
    ]


def test_router_rejects_unknown_csv(tmp_path: Path) -> None:
    path = tmp_path / "unknown.csv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="无法识别 CSV 类型"):
        detect_model_from_file(path)
