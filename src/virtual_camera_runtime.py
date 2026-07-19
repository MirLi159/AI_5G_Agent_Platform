from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import psutil

from src.device_connectors import (
    CameraSnapshot,
    CameraStreamConnector,
    redact_endpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = PROJECT_ROOT / "data" / "runtime" / "virtual_camera_status.json"
SNAPSHOT_PATH = (
    PROJECT_ROOT
    / "data"
    / "ingestion"
    / "virtual_camera"
    / "camera_snapshot.jpg"
)


def _process_matches(pid: int | None, expected_name: str) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        process = psutil.Process(pid)
        return process.is_running() and expected_name in process.name().lower()
    except (psutil.Error, OSError):
        return False


def read_virtual_camera_status(
    status_path: str | Path = STATUS_PATH,
) -> dict[str, Any]:
    path = Path(status_path)
    base: dict[str, Any] = {
        "component": "ai5g_virtual_camera",
        "state": "not_configured",
        "running": False,
        "status_valid": False,
        "status_file_exists": path.is_file(),
        "status_file": str(path.resolve()),
        "mediamtx_alive": False,
        "ffmpeg_alive": False,
    }
    if not path.is_file():
        return base

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return {**base, "state": "invalid_status", "error": str(error)}
    if not isinstance(payload, dict):
        return {
            **base,
            "state": "invalid_status",
            "error": "Virtual camera status must be a JSON object",
        }

    mediamtx_alive = _process_matches(payload.get("mediamtx_pid"), "mediamtx")
    ffmpeg_alive = _process_matches(payload.get("ffmpeg_pid"), "ffmpeg")
    running = (
        payload.get("state") == "running"
        and mediamtx_alive
        and ffmpeg_alive
    )
    safe_payload = {
        **payload,
        "rtsp_url": redact_endpoint(str(payload.get("rtsp_url", ""))),
        "hls_url": redact_endpoint(str(payload.get("hls_url", ""))),
        "api_url": redact_endpoint(str(payload.get("api_url", ""))),
    }
    return {
        **base,
        **safe_payload,
        "state": "running" if running else str(payload.get("state", "stopped")),
        "running": running,
        "status_valid": True,
        "mediamtx_alive": mediamtx_alive,
        "ffmpeg_alive": ffmpeg_alive,
    }


def virtual_camera_readiness(
    status_path: str | Path = STATUS_PATH,
) -> dict[str, Any]:
    status = read_virtual_camera_status(status_path)
    environment_source = os.getenv("AI5G_CAMERA_URL", "").strip()
    runtime_source = str(status.get("rtsp_url", "")).strip()
    source = environment_source or runtime_source
    source_kind = (
        "environment"
        if environment_source
        else "virtual_camera"
        if runtime_source
        else "unconfigured"
    )
    return {
        "configured": bool(source),
        "running": bool(status.get("running")) if source_kind == "virtual_camera" else None,
        "source_kind": source_kind,
        "safe_source": redact_endpoint(source) if source else None,
        "supported_now": ["rtsp", "rtsps", "http_video", "local_video"],
        "recommended_profile": "ONVIF Profile T",
        "virtual_runtime": status,
        "credentials_exposed": False,
    }


def capture_virtual_camera_snapshot(
    output_path: str | Path = SNAPSHOT_PATH,
    status_path: str | Path = STATUS_PATH,
) -> CameraSnapshot:
    readiness = virtual_camera_readiness(status_path)
    source_kind = readiness["source_kind"]
    if not readiness["configured"]:
        raise ValueError(
            "Camera is not configured. Start the virtual camera or set AI5G_CAMERA_URL."
        )
    if source_kind == "virtual_camera" and not readiness["running"]:
        raise ConnectionError(
            "Virtual camera status exists, but FFmpeg or MediaMTX is not running."
        )

    source = (
        os.getenv("AI5G_CAMERA_URL", "").strip()
        if source_kind == "environment"
        else str(readiness["virtual_runtime"]["rtsp_url"])
    )
    return CameraStreamConnector(source).capture(output_path)
