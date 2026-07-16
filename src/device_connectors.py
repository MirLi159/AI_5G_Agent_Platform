from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import cv2
import requests

from src.model_router import detect_model_from_file


DEFAULT_MAX_KPI_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class CollectedArtifact:
    source_type: str
    source: str
    path: str
    filename: str
    collected_at: str
    size_bytes: int
    sha256: str
    model_key: str

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraSnapshot:
    source: str
    path: str
    captured_at: str
    width: int
    height: int
    read_attempts: int

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def redact_endpoint(value: str) -> str:
    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.netloc:
        return value
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path, source_type: str, source: str) -> CollectedArtifact:
    return CollectedArtifact(
        source_type=source_type,
        source=redact_endpoint(source),
        path=str(path.resolve()),
        filename=path.name,
        collected_at=datetime.now().astimezone().isoformat(),
        size_bytes=path.stat().st_size,
        sha256=_sha256(path),
        model_key=detect_model_from_file(path),
    )


class FileDropKpiConnector:
    def __init__(self, source_directory: str | Path, pattern: str = "*.csv") -> None:
        self.source_directory = Path(source_directory)
        self.pattern = pattern

    def latest_source(self) -> Path:
        if not self.source_directory.is_dir():
            raise FileNotFoundError(
                f"KPI drop directory not found: {self.source_directory}"
            )
        candidates = [
            path
            for path in self.source_directory.glob(self.pattern)
            if path.is_file()
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No KPI file matching {self.pattern!r} in {self.source_directory}"
            )
        return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))

    def collect(self, destination_directory: str | Path) -> CollectedArtifact:
        source = self.latest_source()
        destination = Path(destination_directory)
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{uuid4().hex}_{source.name}"
        shutil.copy2(source, target)
        return _artifact(target, "file_drop", str(self.source_directory.resolve()))


class HttpKpiConnector:
    def __init__(
        self,
        url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
        verify_tls: bool = True,
        max_bytes: int = DEFAULT_MAX_KPI_BYTES,
        session: requests.Session | None = None,
    ) -> None:
        if urlsplit(url).scheme not in {"http", "https"}:
            raise ValueError("KPI HTTP connector requires an http:// or https:// URL")
        self.url = url
        self.auth = (username, password) if username is not None else None
        self.headers = headers or {}
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls
        self.max_bytes = max_bytes
        self.session = session or requests.Session()

    def collect(self, destination_directory: str | Path) -> CollectedArtifact:
        destination = Path(destination_directory)
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{uuid4().hex}_kpi.csv"
        partial = target.with_suffix(".csv.part")
        received = 0
        try:
            with self.session.get(
                self.url,
                auth=self.auth,
                headers=self.headers,
                timeout=self.timeout_seconds,
                verify=self.verify_tls,
                stream=True,
            ) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        received += len(chunk)
                        if received > self.max_bytes:
                            raise ValueError(
                                f"KPI response exceeds {self.max_bytes} bytes"
                            )
                        handle.write(chunk)
            partial.replace(target)
            return _artifact(target, "http", self.url)
        except Exception:
            partial.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            raise


class CameraStreamConnector:
    def __init__(
        self,
        source: str | Path | int,
        *,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
        warmup_frames: int = 2,
    ) -> None:
        source_value = str(source) if isinstance(source, Path) else source
        if isinstance(source_value, str):
            local_path = Path(source_value)
            scheme = "" if local_path.exists() else urlsplit(source_value).scheme.lower()
            if scheme and scheme not in {"rtsp", "rtsps", "http", "https"}:
                raise ValueError("Camera source must be RTSP, HTTP(S), a local video, or an index")
        self.source = source_value
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.warmup_frames = max(0, warmup_frames)

    @property
    def safe_source(self) -> str:
        return redact_endpoint(str(self.source))

    def capture(self, output_path: str | Path) -> CameraSnapshot:
        capture = cv2.VideoCapture()
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms)
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms)
        if not capture.open(self.source, cv2.CAP_FFMPEG):
            capture.release()
            raise ConnectionError(f"Cannot open camera source: {self.safe_source}")

        frame = None
        attempts = 0
        try:
            for _ in range(self.warmup_frames + 1):
                attempts += 1
                ok, candidate = capture.read()
                if ok and candidate is not None and candidate.size:
                    frame = candidate
            if frame is None:
                raise ConnectionError(f"Camera produced no frame: {self.safe_source}")
        finally:
            capture.release()

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), frame):
            raise OSError(f"Could not save camera snapshot: {destination}")
        height, width = frame.shape[:2]
        snapshot = CameraSnapshot(
            source=self.safe_source,
            path=str(destination.resolve()),
            captured_at=datetime.now().astimezone().isoformat(),
            width=int(width),
            height=int(height),
            read_attempts=attempts,
        )
        return snapshot
