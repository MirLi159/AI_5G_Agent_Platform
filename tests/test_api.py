import asyncio
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException, UploadFile

from src.api import (
    _write_upload,
    _vision_report,
    connector_readiness,
    diagnose_kpi,
    health,
    inspect_image,
    inspect_virtual_camera,
    require_api_key,
    virtual_camera_snapshot,
    virtual_camera_status,
    virtual_5g_experiment_status,
)
from src.device_connectors import CameraSnapshot


def test_health_reports_artifact_and_cuda_state() -> None:
    payload = health()
    assert payload["status"] in {"ready", "degraded"}
    assert {"model_a", "model_b1", "model_b2", "fire_smoke_yolo"}.issubset(
        payload["artifacts"]
    )


def test_connector_readiness_never_exposes_credentials(monkeypatch) -> None:
    monkeypatch.setenv("AI5G_CAMERA_URL", "rtsp://admin:secret@example.test/live")
    payload = connector_readiness()
    assert payload["camera"]["configured"] is True
    assert payload["credentials_exposed"] is False
    assert "secret" not in str(payload)


def test_virtual_camera_status_uses_shared_readiness(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.api.virtual_camera_readiness",
        lambda: {
            "configured": True,
            "running": True,
            "source_kind": "virtual_camera",
            "safe_source": "rtsp://127.0.0.1:8554/ai5g-camera",
        },
    )

    payload = virtual_camera_status()

    assert payload["configured"] is True
    assert payload["running"] is True


def test_virtual_5g_experiment_endpoint_is_read_only(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.api.experiment_status",
        lambda: {
            "active": None,
            "completed_count": 2,
            "latest_completed": {"scenario": "weak_coverage"},
            "evaluation": {"metrics": {"f1": 0.75}},
            "supported_scenarios": {"normal": {"is_fault": False}},
            "memory_stop_threshold_percent": 93.0,
            "scientific_boundary": "virtual only",
        },
    )

    payload = virtual_5g_experiment_status()

    assert payload["completed_count"] == 2
    assert payload["evaluation"]["metrics"]["f1"] == 0.75
    assert payload["memory_stop_threshold_percent"] == 93.0


def test_virtual_camera_snapshot_endpoint(monkeypatch, tmp_path: Path) -> None:
    snapshot = CameraSnapshot(
        source="rtsp://127.0.0.1:8554/ai5g-camera",
        path=str(tmp_path / "snapshot.jpg"),
        captured_at="2026-07-19T00:00:00+08:00",
        width=640,
        height=360,
        read_attempts=3,
    )
    monkeypatch.setattr(
        "src.api.capture_virtual_camera_snapshot", lambda *args, **kwargs: snapshot
    )

    payload = virtual_camera_snapshot()

    assert payload["snapshot"]["width"] == 640
    assert payload["snapshot"]["source"].startswith("rtsp://127.0.0.1")


def test_virtual_camera_inspection_defaults_to_opencv(
    monkeypatch, tmp_path: Path
) -> None:
    image_path = tmp_path / "snapshot.jpg"
    image_path.write_bytes(b"camera-frame")
    snapshot = CameraSnapshot(
        source="rtsp://127.0.0.1:8554/ai5g-camera",
        path=str(image_path),
        captured_at="2026-07-19T00:00:00+08:00",
        width=640,
        height=360,
        read_attempts=3,
    )
    monkeypatch.setattr(
        "src.api.capture_virtual_camera_snapshot", lambda *args, **kwargs: snapshot
    )
    class FakeReport:
        def model_dump(self, mode="python"):
            return {"diagnostic_status": "insufficient_evidence"}

    monkeypatch.setattr(
        "src.api.run_diagnosis",
        lambda **kwargs: {
            "vision_summary": {"model_scope": "disabled"},
            "report": FakeReport(),
            "tool_trace": ["inspect_image"],
        },
    )

    payload = inspect_virtual_camera()

    assert payload["vision_summary"]["model_scope"] == "disabled"
    assert payload["snapshot"]["height"] == 360


def test_api_key_is_enforced_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("AI5G_API_KEY", "test-key")
    with pytest.raises(HTTPException) as error:
        require_api_key(None)
    assert error.value.status_code == 401
    require_api_key("test-key")


def test_vision_report_supports_opencv_only(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), np.full((480, 640, 3), 120, dtype=np.uint8))
    payload = _vision_report(image_path.read_bytes(), None, False)

    assert payload["vision_summary"]["model_scope"] == "disabled"
    assert payload["report"]["diagnostic_status"] in {
        "provisional",
        "insufficient_evidence",
    }


def test_image_endpoint_accepts_multipart_upload(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.api._vision_report",
        lambda image_content, reference_content, run_yolo: {
            "vision_summary": {"model_scope": "disabled"},
            "report": {"diagnostic_status": "insufficient_evidence"},
            "tool_trace": ["inspect_image"],
        },
    )
    upload = UploadFile(filename="frame.jpg", file=io.BytesIO(b"test-image-content"))
    payload = asyncio.run(
        inspect_image(image=upload, run_yolo=False, reference=None)
    )
    assert payload["vision_summary"]["model_scope"] == "disabled"
    assert payload["report"]["diagnostic_status"] in {
        "provisional",
        "insufficient_evidence",
    }


def test_kpi_endpoint_rejects_unknown_schema() -> None:
    upload = UploadFile(
        filename="unknown.csv", file=io.BytesIO(b"a,b\n1,2\n")
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(diagnose_kpi(upload))
    assert error.value.status_code == 422


def test_large_kpi_upload_is_streamed_to_disk(tmp_path: Path) -> None:
    payload = b"feature_a,feature_b\n" + (b"1,2\n" * 400_000)
    upload = UploadFile(filename="large.csv", file=io.BytesIO(payload))
    destination = tmp_path / "large.csv"

    preview = asyncio.run(
        _write_upload(upload, destination, len(payload) + 1, preview_limit=128)
    )

    assert destination.stat().st_size == len(payload)
    assert preview == payload[:128]


def test_streamed_upload_removes_partial_file_when_too_large(
    tmp_path: Path,
) -> None:
    upload = UploadFile(filename="too-large.csv", file=io.BytesIO(b"123456"))
    destination = tmp_path / "too-large.csv"

    with pytest.raises(HTTPException) as error:
        asyncio.run(_write_upload(upload, destination, 5))

    assert error.value.status_code == 413
    assert not destination.exists()
