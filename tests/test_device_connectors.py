from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.device_connectors import (
    CameraStreamConnector,
    FileDropKpiConnector,
    redact_endpoint,
)
from src.shield_adapter import FEATURE_COLUMNS


def _write_shield_csv(path: Path) -> None:
    data = pd.DataFrame([{feature: 0.0 for feature in FEATURE_COLUMNS}])
    data.insert(0, "timestep", "2026-01-01T00:00:00")
    data.to_csv(path, index=False)


def test_file_drop_collects_latest_kpi_and_identifies_model(tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    drop.mkdir()
    source = drop / "shield.csv"
    _write_shield_csv(source)

    artifact = FileDropKpiConnector(drop).collect(tmp_path / "spool")

    assert artifact.model_key == "model_b2"
    assert artifact.size_bytes > 0
    assert len(artifact.sha256) == 64
    assert Path(artifact.path).exists()


def test_redact_endpoint_removes_credentials_and_query() -> None:
    value = "rtsp://admin:secret@192.0.2.10:554/live?token=abc"
    assert redact_endpoint(value) == "rtsp://192.0.2.10:554/live"


def test_camera_connector_captures_local_video_frame(tmp_path: Path) -> None:
    video = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (160, 120),
    )
    assert writer.isOpened()
    for value in (40, 80, 120):
        writer.write(np.full((120, 160, 3), value, dtype=np.uint8))
    writer.release()

    snapshot = CameraStreamConnector(video, warmup_frames=1).capture(
        tmp_path / "snapshot.jpg"
    )

    assert snapshot.width == 160
    assert snapshot.height == 120
    assert Path(snapshot.path).exists()
