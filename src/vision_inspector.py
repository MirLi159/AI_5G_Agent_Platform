from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from ultralytics import YOLO

from src.opencv_inspector import (
    OpenCVInspector,
    annotate_inspection,
    assess_image_quality,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VISION_PIPELINE_VERSION = "2.0.0"
GENERIC_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"
FIRE_SMOKE_MODEL_PATH = PROJECT_ROOT / "models" / "fire_smoke_yolo11n.pt"
FURG_EXTERNAL_VALIDATION_PATH = PROJECT_ROOT / "reports" / "furg_external_validation.json"
DEFAULT_MODEL_PATH = (
    FIRE_SMOKE_MODEL_PATH if FIRE_SMOKE_MODEL_PATH.exists() else GENERIC_MODEL_PATH
)
DEMO_IMAGE_PATH = (
    PROJECT_ROOT / "data" / "external" / "yolo_demo" / "bus.jpg"
)
DEMO_OUTPUT_PATH = PROJECT_ROOT / "reports" / "yolo_demo_annotated.jpg"
DEMO_SUMMARY_PATH = PROJECT_ROOT / "reports" / "yolo_demo_summary.json"


def decode_image(content: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image")
    return image


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


class VisionInspector:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        confidence: float = 0.35,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self._model: YOLO | None = None
        self.device: int | str | None = None
        self.opencv = OpenCVInspector()

    def _load_model(self) -> YOLO:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"YOLO model not found: {self.model_path}")
            import torch
            from ultralytics import YOLO

            self.device = 0 if torch.cuda.is_available() else "cpu"
            self._model = YOLO(str(self.model_path))
        return self._model

    def inspect(
        self,
        image: np.ndarray,
        reference_image: np.ndarray | None = None,
        run_yolo: bool = True,
    ) -> tuple[dict[str, Any], np.ndarray]:
        opencv_summary, opencv_annotated = self.opencv.inspect(
            image, reference_image=reference_image
        )
        detections: list[dict[str, Any]] = []
        inference_ms = 0.0
        if run_yolo:
            prediction = self._load_model().predict(
                source=image,
                conf=self.confidence,
                device=self.device,
                verbose=False,
            )[0]
            if prediction.boxes is not None:
                for box in prediction.boxes:
                    class_id = int(box.cls.item())
                    detections.append(
                        {
                            "class_id": class_id,
                            "class_name": prediction.names[class_id],
                            "confidence": round(float(box.conf.item()), 4),
                            "bbox_xyxy": [
                                round(float(value), 1) for value in box.xyxy[0]
                            ],
                        }
                    )
            annotated = prediction.plot()
            annotated = annotate_inspection(
                annotated,
                opencv_summary["quality"],
                opencv_summary["scene_comparison"],
            )
            inference_ms = round(float(prediction.speed.get("inference", 0)), 2)
        else:
            annotated = opencv_annotated

        observed_classes = sorted({item["class_name"] for item in detections})
        model_scope = (
            "disabled"
            if not run_yolo
            else "specialized_fire_smoke"
            if {str(value).lower() for value in prediction.names.values()}
            & {"fire", "smoke"}
            else "generic_coco"
        )
        fire_smoke = (
            [
                item
                for item in detections
                if item["class_name"].lower() in {"fire", "smoke"}
            ]
            if model_scope == "specialized_fire_smoke"
            else []
        )
        if run_yolo and self.device == 0:
            import torch

            device_name = torch.cuda.get_device_name(0)
        elif run_yolo:
            device_name = "CPU"
        else:
            device_name = "not_used"
        alerts = list(opencv_summary["domain_alerts"])
        if fire_smoke:
            alerts.append("fire_or_smoke")
        summary = {
            **opencv_summary,
            "model_path": str(self.model_path),
            "model_scope": model_scope,
            "site_validation_status": (
                (
                    "public_external_completed"
                    if FURG_EXTERNAL_VALIDATION_PATH.exists()
                    else "not_started"
                )
                if model_scope == "specialized_fire_smoke"
                else "not_applicable"
            ),
            "yolo_enabled": run_yolo,
            "device": device_name,
            "confidence_threshold": self.confidence,
            "detection_count": len(detections),
            "observed_classes": observed_classes,
            "detections": detections,
            "domain_alerts": list(dict.fromkeys(alerts)),
            "inference_ms": inference_ms,
        }
        return summary, annotated


def main() -> None:
    image = load_image(DEMO_IMAGE_PATH)
    summary, annotated = VisionInspector().inspect(image)
    DEMO_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEMO_OUTPUT_PATH), annotated)
    DEMO_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Annotated image: {DEMO_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
