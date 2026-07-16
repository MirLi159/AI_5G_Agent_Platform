from pathlib import Path

import numpy as np

from src.opencv_inspector import (
    OpenCVInspector,
    assess_image_quality,
    compare_frames,
)
from src.report_generator import create_report
from src.vision_inspector import VisionInspector


def _checkerboard(height: int = 480, width: int = 640) -> np.ndarray:
    y, x = np.indices((height, width))
    gray = (((x // 16) + (y // 16)) % 2 * 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def test_textured_well_exposed_image_passes_quality_gate() -> None:
    quality = assess_image_quality(_checkerboard())
    assert quality["quality_score"] == 100
    assert quality["quality_status"] == "good"
    assert quality["quality_flags"] == []
    assert quality["suitable_for_detection"] is True


def test_flat_frame_is_reported_as_possible_obstruction() -> None:
    flat = np.full((480, 640, 3), 120, dtype=np.uint8)
    quality = assess_image_quality(flat)
    assert "low_contrast" in quality["quality_flags"]
    assert "blurry" in quality["quality_flags"]
    assert "possible_obstruction" in quality["quality_flags"]
    assert quality["suitable_for_detection"] is False


def test_random_sensor_noise_is_measured_and_flagged() -> None:
    random = np.random.default_rng(42)
    noisy = random.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    quality = assess_image_quality(noisy)
    assert quality["noise_score"] > 18
    assert "excessive_noise" in quality["quality_flags"]


def test_fixed_camera_comparison_detects_structural_change() -> None:
    reference = np.full((480, 640, 3), 100, dtype=np.uint8)
    current = reference.copy()
    current[130:350, 180:460] = 230
    comparison = compare_frames(reference, current)
    assert comparison["status"] == "change_detected"
    assert comparison["changed_pixel_ratio"] > 0.05
    assert comparison["changed_regions"]


def test_fixed_camera_comparison_separates_global_illumination_change() -> None:
    reference = np.full((480, 640, 3), 90, dtype=np.uint8)
    current = np.full((480, 640, 3), 150, dtype=np.uint8)
    comparison = compare_frames(reference, current)
    assert comparison["status"] == "illumination_change"
    assert comparison["brightness_delta"] == 60.0


def test_opencv_only_mode_does_not_require_yolo_model(tmp_path: Path) -> None:
    inspector = VisionInspector(model_path=tmp_path / "missing.pt")
    summary, annotated = inspector.inspect(_checkerboard(), run_yolo=False)
    assert summary["yolo_enabled"] is False
    assert summary["model_scope"] == "disabled"
    assert summary["detection_count"] == 0
    assert summary["device"] == "not_used"
    assert annotated.shape == (480, 640, 3)


def test_opencv_obstruction_alert_reaches_agent_report() -> None:
    flat = np.full((480, 640, 3), 120, dtype=np.uint8)
    summary, _ = VisionInspector(model_path="missing.pt").inspect(
        flat, run_yolo=False
    )
    report = create_report(None, summary, ["inspect_image"])
    assert "camera_obstruction" in report.fault_types
    assert "image_quality_low" in report.fault_types
    assert report.risk_score >= 65
    assert any("疑似遮挡" in item for item in report.evidence)


def test_opencv_inspector_exposes_thresholds_and_pipeline() -> None:
    summary, annotated = OpenCVInspector().inspect(_checkerboard())
    assert summary["opencv_version"]
    assert "entropy_and_edges" in summary["pipeline"]
    assert summary["thresholds"]["minimum_width"] == 640
    assert summary["processing_ms"] >= 0
    assert annotated.shape == (480, 640, 3)
