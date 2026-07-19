from pathlib import Path

import cv2
import numpy as np
import pytest

from src.agent import VISION_INSPECTOR, run_diagnosis
from src.report_generator import create_report
from src.vision_inspector import assess_image_quality


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_A_SAMPLE = PROJECT_ROOT / "data" / "processed" / "live_pm_ui_sample.csv"


def test_image_quality_flags_dark_low_resolution_image() -> None:
    dark_image = np.zeros((240, 320, 3), dtype=np.uint8)
    quality = assess_image_quality(dark_image)
    assert {"low_resolution", "too_dark", "blurry"}.issubset(
        quality["quality_flags"]
    )
    assert quality["suitable_for_detection"] is False


def test_agent_routes_commercial_kpi_to_model_a() -> None:
    if not MODEL_A_SAMPLE.exists():
        pytest.skip("Model A real-data sample is not prepared")
    state = run_diagnosis(MODEL_A_SAMPLE)
    assert state["kpi_model"] == "model_a"
    assert state["tool_trace"] == [
        "select_kpi_model",
        "analyze_model_a",
        "search_fault_knowledge",
        "assess_evidence",
        "generate_report",
        "save_diagnosis_history",
    ]
    assert state["report"].kpi_summary["model_key"] == "model_a"
    assert state["report"].vision_summary is None


def test_agent_image_only_route_without_loading_yolo(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "inspection.jpg"
    cv2.imwrite(str(image_path), np.full((480, 640, 3), 120, dtype=np.uint8))
    fake_summary = {
        "quality": {
            "width": 640,
            "height": 480,
            "brightness": 120,
            "blur_score": 100,
            "quality_flags": [],
            "suitable_for_detection": True,
        },
        "detection_count": 0,
        "observed_classes": [],
        "domain_alerts": [],
    }

    def fake_inspect(image):
        return fake_summary, image

    monkeypatch.setattr(VISION_INSPECTOR, "inspect", fake_inspect)
    state = run_diagnosis(image_path=image_path)
    assert state["tool_trace"] == [
        "inspect_image",
        "search_fault_knowledge",
        "assess_evidence",
        "generate_report",
        "save_diagnosis_history",
    ]
    assert state["report"].kpi_summary is None
    assert state["report"].vision_summary["detection_count"] == 0


def test_agent_can_explicitly_disable_yolo(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "virtual-camera.jpg"
    cv2.imwrite(str(image_path), np.full((360, 640, 3), 100, dtype=np.uint8))
    observed = {}

    def fake_inspect(image, *, run_yolo=True):
        observed["run_yolo"] = run_yolo
        return {
            "quality": {"quality_flags": []},
            "yolo_enabled": run_yolo,
            "detection_count": 0,
            "observed_classes": [],
            "domain_alerts": [],
        }, image

    monkeypatch.setattr(VISION_INSPECTOR, "inspect", fake_inspect)

    state = run_diagnosis(image_path=image_path, run_yolo=False)

    assert observed["run_yolo"] is False
    assert state["tool_trace"][0] == "inspect_image"


def test_agent_requires_an_input() -> None:
    with pytest.raises(ValueError, match="At least one"):
        run_diagnosis()


def test_agent_report_names_most_likely_spotlight_source() -> None:
    summary = {
        "model_key": "model_b1",
        "model_name": "Two-stage Random Forest",
        "rows": 10,
        "fused_anomaly_count": 4,
        "fused_anomaly_rate": 0.4,
        "risk_score": 60.0,
        "fault_types": ["spotlight_radio_anomaly"],
        "fault_counts": {"spotlight_radio_anomaly": 4},
        "most_likely_source": "radio",
        "likely_source_distribution": {"radio": 4},
    }

    report = create_report(summary, None, ["analyze_model_b1"])

    assert any("最可能来自无线侧" in item for item in report.evidence)
