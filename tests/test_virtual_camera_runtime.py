from pathlib import Path

from src.device_connectors import CameraSnapshot
from src.virtual_camera_runtime import (
    capture_virtual_camera_snapshot,
    read_virtual_camera_status,
    virtual_camera_readiness,
)


def _write_status(path: Path) -> None:
    path.write_text(
        """{
  "component": "ai5g_virtual_camera",
  "state": "running",
  "mediamtx_pid": 101,
  "ffmpeg_pid": 102,
  "rtsp_url": "rtsp://admin:secret@127.0.0.1:8554/ai5g-camera?token=x",
  "hls_url": "http://127.0.0.1:8888/ai5g-camera/index.m3u8",
  "width": 640,
  "height": 360,
  "frame_rate": 10
}
""",
        encoding="utf-8",
    )


def test_runtime_status_requires_both_managed_processes(
    tmp_path: Path, monkeypatch
) -> None:
    status_path = tmp_path / "status.json"
    _write_status(status_path)
    monkeypatch.setattr(
        "src.virtual_camera_runtime._process_matches",
        lambda pid, expected: (pid, expected) in {(101, "mediamtx"), (102, "ffmpeg")},
    )

    payload = read_virtual_camera_status(status_path)

    assert payload["running"] is True
    assert payload["mediamtx_alive"] is True
    assert payload["ffmpeg_alive"] is True
    assert "secret" not in payload["rtsp_url"]
    assert "token" not in payload["rtsp_url"]


def test_runtime_status_rejects_stale_pid_file(tmp_path: Path, monkeypatch) -> None:
    status_path = tmp_path / "status.json"
    _write_status(status_path)
    monkeypatch.setattr(
        "src.virtual_camera_runtime._process_matches", lambda pid, expected: False
    )

    payload = read_virtual_camera_status(status_path)

    assert payload["status_valid"] is True
    assert payload["running"] is False


def test_readiness_prefers_environment_camera_and_redacts_secret(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(
        "AI5G_CAMERA_URL", "rtsp://operator:secret@example.test/live?token=x"
    )

    payload = virtual_camera_readiness(tmp_path / "missing.json")

    assert payload["configured"] is True
    assert payload["source_kind"] == "environment"
    assert payload["running"] is None
    assert payload["safe_source"] == "rtsp://example.test/live"
    assert "secret" not in str(payload)


def test_capture_uses_running_virtual_camera(tmp_path: Path, monkeypatch) -> None:
    status_path = tmp_path / "status.json"
    output_path = tmp_path / "snapshot.jpg"
    _write_status(status_path)
    monkeypatch.delenv("AI5G_CAMERA_URL", raising=False)
    monkeypatch.setattr(
        "src.virtual_camera_runtime._process_matches", lambda pid, expected: True
    )
    expected = CameraSnapshot(
        source="rtsp://127.0.0.1:8554/ai5g-camera",
        path=str(output_path),
        captured_at="2026-07-19T00:00:00+08:00",
        width=640,
        height=360,
        read_attempts=3,
    )
    monkeypatch.setattr(
        "src.virtual_camera_runtime.CameraStreamConnector.capture",
        lambda self, path: expected,
    )

    snapshot = capture_virtual_camera_snapshot(output_path, status_path)

    assert snapshot == expected
