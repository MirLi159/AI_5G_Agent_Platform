from __future__ import annotations

import csv
import hmac
import io
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

from src.agent import run_diagnosis
from src.agent_evidence import assess_diagnostic_evidence
from src.artifact_paths import (
    FIRE_SMOKE_MODEL_PATH,
    FIRE_SMOKE_TRAINING_PATH,
    MODEL_B2_PATH,
)
from src.database import get_diagnosis, save_diagnosis
from src.fault_knowledge import entries_for_faults
from src.model_a import MODEL_PATH as MODEL_A_PATH
from src.model_b1 import MODEL_PATH as MODEL_B1_PATH
from src.model_router import detect_model_from_columns
from src.report_generator import create_report
from src.runtime_resources import nvidia_gpu_status
from src.virtual_camera_runtime import (
    SNAPSHOT_PATH as VIRTUAL_CAMERA_SNAPSHOT_PATH,
    capture_virtual_camera_snapshot,
    virtual_camera_readiness,
)
from src.virtual_5g_experiments import experiment_status
from src.vision_inspector import VisionInspector, decode_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_KPI_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024
API_VISION_INSPECTOR = VisionInspector()

app = FastAPI(
    title="AI_5G Edge Diagnosis API",
    version="0.6.0",
    description=(
        "Read-only 5G KPI and camera diagnosis API. Model outputs are triage "
        "candidates unless external ground truth is available."
    ),
)


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    expected = os.getenv("AI5G_API_KEY")
    if expected and (x_api_key is None or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid API key")


async def _read_upload(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    received = 0
    while chunk := await upload.read(1024 * 1024):
        received += len(chunk)
        if received > limit:
            raise HTTPException(status_code=413, detail="Upload exceeds size limit")
        chunks.append(chunk)
    return b"".join(chunks)


async def _write_upload(
    upload: UploadFile,
    destination: Path,
    limit: int,
    *,
    preview_limit: int = 1024 * 1024,
) -> bytes:
    """Stream an upload to disk and retain only a small schema preview."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    preview = bytearray()
    received = 0
    try:
        with destination.open("wb") as handle:
            while chunk := await upload.read(1024 * 1024):
                received += len(chunk)
                if received > limit:
                    raise HTTPException(
                        status_code=413,
                        detail="Upload exceeds size limit",
                    )
                remaining = preview_limit - len(preview)
                if remaining > 0:
                    preview.extend(chunk[:remaining])
                handle.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return bytes(preview)


def _artifact_status() -> dict[str, bool]:
    return {
        "model_a": MODEL_A_PATH.exists(),
        "model_b1": MODEL_B1_PATH.exists(),
        "model_b2": MODEL_B2_PATH.exists(),
        "generic_yolo": (PROJECT_ROOT / "models" / "yolo11n.pt").exists(),
        "fire_smoke_yolo": FIRE_SMOKE_MODEL_PATH.exists(),
    }


@app.get("/health")
def health() -> dict:
    artifacts = _artifact_status()
    gpu_status = nvidia_gpu_status()
    return {
        "status": "ready" if all(artifacts[key] for key in ("model_a", "model_b1", "model_b2")) else "degraded",
        "timestamp": datetime.now().astimezone().isoformat(),
        "version": app.version,
        "cuda_available": gpu_status["available"],
        "cuda_device": gpu_status["device"],
        "cuda_probe": gpu_status["probe"],
        "api_key_required": bool(os.getenv("AI5G_API_KEY")),
        "artifacts": artifacts,
    }


@app.get("/connectors/readiness", dependencies=[Depends(require_api_key)])
def connector_readiness() -> dict:
    camera = virtual_camera_readiness()
    virtual_5g = experiment_status()
    return {
        "kpi": {
            "configured": bool(
                os.getenv("AI5G_KPI_DROP_DIR") or os.getenv("AI5G_KPI_URL")
            ),
            "supported_now": ["csv_file_drop", "http_csv"],
            "pending_device_profile": ["oran_o1", "netconf", "restconf", "snmp", "vendor_pm"],
        },
        "camera": camera,
        "virtual_5g_experiments": {
            "active": virtual_5g["active"],
            "completed_count": virtual_5g["completed_count"],
            "evaluation_available": virtual_5g["evaluation"] is not None,
            "memory_stop_threshold_percent": virtual_5g[
                "memory_stop_threshold_percent"
            ],
        },
        "credentials_exposed": False,
        "fire_smoke": {
            "specialized_model_available": FIRE_SMOKE_MODEL_PATH.exists(),
            "public_training_report_available": FIRE_SMOKE_TRAINING_PATH.exists(),
            "site_validation_status": "not_started",
        },
    }


@app.get(
    "/connectors/virtual-5g/experiments",
    dependencies=[Depends(require_api_key)],
)
def virtual_5g_experiment_status() -> dict:
    return experiment_status()


@app.get(
    "/connectors/virtual-camera",
    dependencies=[Depends(require_api_key)],
)
def virtual_camera_status() -> dict:
    return virtual_camera_readiness()


@app.post(
    "/connectors/virtual-camera/snapshot",
    dependencies=[Depends(require_api_key)],
)
def virtual_camera_snapshot() -> dict:
    try:
        snapshot = capture_virtual_camera_snapshot()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (ConnectionError, OSError, cv2.error) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"snapshot": snapshot.model_dump()}


@app.post("/diagnose/kpi", dependencies=[Depends(require_api_key)])
async def diagnose_kpi(file: Annotated[UploadFile, File()]) -> dict:
    suffix = Path(file.filename or "kpi.csv").suffix.lower()
    if suffix != ".csv":
        raise HTTPException(status_code=415, detail="KPI input must be a CSV file")
    with TemporaryDirectory(prefix="ai5g-kpi-") as temporary:
        path = Path(temporary) / "input.csv"
        preview = await _write_upload(file, path, MAX_KPI_UPLOAD_BYTES)
        try:
            text_header = preview.decode("utf-8-sig", errors="strict")
            header = next(csv.reader(io.StringIO(text_header)))
            detect_model_from_columns(header)
        except (UnicodeDecodeError, StopIteration, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        try:
            state = run_diagnosis(path, None)
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "report": state["report"].model_dump(mode="json"),
        "tool_trace": state["tool_trace"],
    }


def _vision_report(image_content: bytes, reference_content: bytes | None, run_yolo: bool) -> dict:
    image = decode_image(image_content)
    reference = decode_image(reference_content) if reference_content else None
    summary, _ = API_VISION_INSPECTOR.inspect(
        image,
        reference_image=reference,
        run_yolo=run_yolo,
    )
    fault_types = list(summary.get("domain_alerts", []))
    if summary.get("quality", {}).get("quality_flags"):
        fault_types.append("image_quality_low")
    knowledge = entries_for_faults(list(dict.fromkeys(fault_types))) if fault_types else []
    trace = ["inspect_image", "search_fault_knowledge", "assess_evidence", "generate_report"]
    evidence = assess_diagnostic_evidence(None, summary, knowledge)
    report = create_report(None, summary, trace, knowledge, evidence)
    save_diagnosis(report)
    return {
        "report": report.model_dump(mode="json"),
        "vision_summary": summary,
        "tool_trace": [*trace, "save_diagnosis_history"],
    }


@app.post(
    "/connectors/virtual-camera/inspect",
    dependencies=[Depends(require_api_key)],
)
def inspect_virtual_camera(run_yolo: bool = False) -> dict:
    try:
        snapshot = capture_virtual_camera_snapshot(VIRTUAL_CAMERA_SNAPSHOT_PATH)
        state = run_diagnosis(
            image_path=Path(snapshot.path),
            run_yolo=run_yolo,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (ConnectionError, OSError, cv2.error) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "snapshot": snapshot.model_dump(),
        "report": state["report"].model_dump(mode="json"),
        "vision_summary": state["vision_summary"],
        "tool_trace": state["tool_trace"],
    }


@app.post("/inspect/image", dependencies=[Depends(require_api_key)])
async def inspect_image(
    image: Annotated[UploadFile, File()],
    run_yolo: Annotated[bool, Form()] = True,
    reference: Annotated[UploadFile | None, File()] = None,
) -> dict:
    image_content = await _read_upload(image, MAX_IMAGE_UPLOAD_BYTES)
    reference_content = (
        await _read_upload(reference, MAX_IMAGE_UPLOAD_BYTES) if reference else None
    )
    try:
        return _vision_report(image_content, reference_content, run_yolo)
    except (ValueError, FileNotFoundError, cv2.error) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/reports/{report_id}", dependencies=[Depends(require_api_key)])
def report_by_id(report_id: str) -> dict:
    report = get_diagnosis(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report
