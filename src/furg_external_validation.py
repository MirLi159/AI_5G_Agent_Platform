from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FURG_ROOT = Path(r"D:\Codex\work\furg-fire-dataset")
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fire_smoke_yolo11n.pt"
AUDIT_PATH = PROJECT_ROOT / "reports" / "furg_dataset_audit.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "furg_external_validation.json"
FRAME_METRICS_PATH = PROJECT_ROOT / "reports" / "furg_external_frame_metrics.csv"
VIDEO_METRICS_PATH = PROJECT_ROOT / "reports" / "furg_external_video_metrics.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "furg_external_validation.md"


def _annotation_values(node: ET.Element) -> list[float]:
    text = " ".join(node.itertext()).strip()
    if not text:
        return []
    return [float(value) for value in text.split()]


def parse_furg_annotation(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    root = ET.parse(source).getroot()
    declared_file_name = root.findtext("fileName", "")
    file_name = declared_file_name.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    frames: dict[int, list[list[float]]] = {}
    invalid_annotation_rows = 0
    frames_node = root.find("frames")
    for frame_node in ([] if frames_node is None else frames_node.findall("_")):
        frame_number = int(frame_node.findtext("frameNumber", "-1"))
        boxes: list[list[float]] = []
        annotations = frame_node.find("annotations")
        for annotation in ([] if annotations is None else annotations.findall("_")):
            values = _annotation_values(annotation)
            if not values:
                continue
            if len(values) % 4:
                invalid_annotation_rows += 1
                continue
            for index in range(0, len(values), 4):
                x, y, width, height = values[index : index + 4]
                boxes.append([x, y, x + width, y + height])
        frames[frame_number] = boxes
    return {
        "xml_path": str(source),
        "file_name": file_name,
        "declared_file_name": declared_file_name,
        "declared_fps": float(root.findtext("frameRate", "0") or 0),
        "declared_width": int(root.findtext("frameWidth", "0") or 0),
        "declared_height": int(root.findtext("frameHeight", "0") or 0),
        "frames": frames,
        "invalid_annotation_rows": invalid_annotation_rows,
    }


def _git_commit(root: Path) -> str | None:
    head = root / ".git" / "HEAD"
    if not head.exists():
        return None
    head_value = head.read_text(encoding="utf-8").strip()
    if not head_value.startswith("ref: "):
        return head_value
    ref = root / ".git" / head_value.removeprefix("ref: ")
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def audit_furg_dataset(root: str | Path = DEFAULT_FURG_ROOT) -> dict[str, Any]:
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"FURG dataset not found: {dataset_root}")
    videos = {path.name.casefold(): path for path in dataset_root.glob("*.mp4")}
    rows = []
    total_invalid_boxes = 0
    total_boxes = 0
    for xml_path in sorted(dataset_root.glob("*.xml")):
        annotation = parse_furg_annotation(xml_path)
        video = videos.get(annotation["file_name"].casefold())
        frame_count = 0
        fps = 0.0
        readable = False
        if video is not None:
            capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
            readable = capture.isOpened()
            if readable:
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(capture.get(cv2.CAP_PROP_FPS))
            capture.release()
        invalid_boxes = 0
        box_count = 0
        width = annotation["declared_width"]
        height = annotation["declared_height"]
        for boxes in annotation["frames"].values():
            for x1, y1, x2, y2 in boxes:
                box_count += 1
                invalid_boxes += int(
                    x1 < 0
                    or y1 < 0
                    or x2 <= x1
                    or y2 <= y1
                    or x2 > width
                    or y2 > height
                )
        total_boxes += box_count
        total_invalid_boxes += invalid_boxes
        rows.append(
            {
                "video": video.name if video else annotation["file_name"],
                "xml": xml_path.name,
                "paired": video is not None,
                "readable": readable,
                "video_frames": frame_count,
                "xml_frames": len(annotation["frames"]),
                "frame_count_difference": len(annotation["frames"]) - frame_count,
                "fps": fps,
                "annotated_frames": sum(bool(boxes) for boxes in annotation["frames"].values()),
                "boxes": box_count,
                "invalid_boxes": invalid_boxes,
                "invalid_annotation_rows": annotation["invalid_annotation_rows"],
            }
        )
    paired_names = {str(row["video"]).casefold() for row in rows if row["paired"]}
    unpaired_videos = sorted(path.name for key, path in videos.items() if key not in paired_names)
    result = {
        "dataset": "FURG Fire Dataset",
        "root": str(dataset_root),
        "official_url": "https://github.com/steffensbola/furg-fire-dataset",
        "license": "CC0-1.0",
        "git_commit": _git_commit(dataset_root),
        "videos": len(videos),
        "xml_files": len(rows),
        "paired_video_xml": sum(row["paired"] for row in rows),
        "readable_videos": sum(row["readable"] for row in rows),
        "positive_videos": sum(row["annotated_frames"] > 0 for row in rows),
        "negative_videos": sum(row["annotated_frames"] == 0 for row in rows),
        "annotated_boxes": total_boxes,
        "invalid_boxes": total_invalid_boxes,
        "unpaired_videos": unpaired_videos,
        "rows": rows,
        "quality_status": (
            "ready_for_external_sampled_validation"
            if len(videos) == len(rows) == sum(row["paired"] for row in rows)
            and len(rows) == sum(row["readable"] for row in rows)
            and total_invalid_boxes == 0
            else "review_required"
        ),
        "known_limitations": [
            "Several XML files differ from decoded frame counts by one to three frames.",
            "FURG annotates flame rectangles, not smoke; smoke predictions are outside this evaluation target.",
            "The scenes are public mobile/robot fire videos, not target equipment-room footage.",
        ],
    }
    return result


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, float(first[2] - first[0])) * max(
        0.0, float(first[3] - first[1])
    )
    second_area = max(0.0, float(second[2] - second[0])) * max(
        0.0, float(second[3] - second[1])
    )
    return intersection / max(first_area + second_area - intersection, 1e-12)


def _match_boxes(
    ground_truth: list[list[float]],
    predictions: list[dict[str, Any]],
    iou_threshold: float,
) -> tuple[int, int, int, list[dict[str, Any]]]:
    matched: set[int] = set()
    records = []
    true_positives = 0
    for prediction in sorted(
        predictions, key=lambda item: float(item["confidence"]), reverse=True
    ):
        box = np.asarray(prediction["bbox_xyxy"], dtype=float)
        candidates = [
            (index, _iou(box, np.asarray(target, dtype=float)))
            for index, target in enumerate(ground_truth)
            if index not in matched
        ]
        best_index, best_iou = max(candidates, key=lambda item: item[1], default=(-1, 0.0))
        is_true_positive = best_iou >= iou_threshold
        if is_true_positive:
            matched.add(best_index)
            true_positives += 1
        records.append(
            {
                "confidence": float(prediction["confidence"]),
                "is_true_positive": int(is_true_positive),
            }
        )
    false_positives = len(predictions) - true_positives
    false_negatives = len(ground_truth) - true_positives
    return true_positives, false_positives, false_negatives, records


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def _average_precision(records: list[dict[str, Any]], ground_truth_count: int) -> float:
    if not records or ground_truth_count <= 0:
        return 0.0
    ordered = sorted(records, key=lambda item: item["confidence"], reverse=True)
    true_positive = np.cumsum([item["is_true_positive"] for item in ordered])
    false_positive = np.cumsum([1 - item["is_true_positive"] for item in ordered])
    recall = true_positive / ground_truth_count
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    return float(
        np.mean(
            [
                np.max(precision[recall >= level], initial=0.0)
                for level in np.linspace(0.0, 1.0, 101)
            ]
        )
    )


def run_furg_external_validation(
    dataset_root: str | Path = DEFAULT_FURG_ROOT,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    confidence: float = 0.35,
    iou_threshold: float = 0.50,
    sample_fps: float = 1.0,
    batch_size: int = 8,
    output_directory: str | Path | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    root = Path(dataset_root)
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Fire/smoke model not found: {model_file}")
    output_root = Path(output_directory) if output_directory else PROJECT_ROOT / "reports"
    output_root.mkdir(parents=True, exist_ok=True)
    audit = audit_furg_dataset(root)
    (output_root / AUDIT_PATH.name).write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if audit["quality_status"] != "ready_for_external_sampled_validation":
        raise ValueError("FURG source audit failed; external evaluation was not started")

    device: int | str = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = 0
    except ImportError:
        pass
    model = YOLO(str(model_file))
    frame_rows: list[dict[str, Any]] = []
    object_records: list[dict[str, Any]] = []
    started = time.perf_counter()

    for audit_row in audit["rows"]:
        xml_path = root / audit_row["xml"]
        video_path = root / audit_row["video"]
        annotation = parse_furg_annotation(xml_path)
        capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, round(fps / sample_fps))
        sample_numbers = list(range(0, min(frame_count, len(annotation["frames"])), stride))
        for offset in range(0, len(sample_numbers), batch_size):
            batch_numbers = sample_numbers[offset : offset + batch_size]
            images = []
            valid_numbers = []
            for frame_number in batch_numbers:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
                if ok and frame is not None:
                    images.append(frame)
                    valid_numbers.append(frame_number)
            if not images:
                continue
            inference_started = time.perf_counter()
            results = model.predict(
                source=images,
                conf=confidence,
                imgsz=640,
                device=device,
                verbose=False,
            )
            per_frame_ms = (time.perf_counter() - inference_started) * 1000 / len(images)
            for frame_number, result in zip(valid_numbers, results, strict=True):
                predictions = []
                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls.item())
                        if str(result.names[class_id]).casefold() != "fire":
                            continue
                        predictions.append(
                            {
                                "confidence": float(box.conf.item()),
                                "bbox_xyxy": box.xyxy[0].detach().cpu().numpy().tolist(),
                            }
                        )
                ground_truth = annotation["frames"].get(frame_number, [])
                tp, fp, fn, records = _match_boxes(
                    ground_truth, predictions, iou_threshold
                )
                object_records.extend(records)
                frame_rows.append(
                    {
                        "video": video_path.name,
                        "frame_number": frame_number,
                        "time_seconds": frame_number / max(fps, 1e-12),
                        "ground_truth_boxes": len(ground_truth),
                        "predicted_fire_boxes": len(predictions),
                        "object_tp": tp,
                        "object_fp": fp,
                        "object_fn": fn,
                        "ground_truth_positive": int(bool(ground_truth)),
                        "predicted_positive": int(bool(predictions)),
                        "inference_ms": per_frame_ms,
                    }
                )
        capture.release()

    frame_metrics = pd.DataFrame(frame_rows)
    frame_metrics_path = output_root / FRAME_METRICS_PATH.name
    video_metrics_path = output_root / VIDEO_METRICS_PATH.name
    frame_metrics.to_csv(frame_metrics_path, index=False, encoding="utf-8")

    frame_tp = int(
        ((frame_metrics["ground_truth_positive"] == 1) & (frame_metrics["predicted_positive"] == 1)).sum()
    )
    frame_fp = int(
        ((frame_metrics["ground_truth_positive"] == 0) & (frame_metrics["predicted_positive"] == 1)).sum()
    )
    frame_fn = int(
        ((frame_metrics["ground_truth_positive"] == 1) & (frame_metrics["predicted_positive"] == 0)).sum()
    )
    frame_tn = int(
        ((frame_metrics["ground_truth_positive"] == 0) & (frame_metrics["predicted_positive"] == 0)).sum()
    )
    frame_summary = _binary_metrics(frame_tp, frame_fp, frame_fn, frame_tn)
    object_summary = _binary_metrics(
        int(frame_metrics["object_tp"].sum()),
        int(frame_metrics["object_fp"].sum()),
        int(frame_metrics["object_fn"].sum()),
        0,
    )
    object_summary["ap50_101_point"] = _average_precision(
        object_records, int(frame_metrics["ground_truth_boxes"].sum())
    )

    video_rows = []
    for video, group in frame_metrics.groupby("video", sort=True):
        positive = bool(group["ground_truth_positive"].any())
        predicted = bool(group["predicted_positive"].any())
        first_gt = group.loc[group["ground_truth_positive"].eq(1), "time_seconds"].min()
        first_detection_after_gt = group.loc[
            group["predicted_positive"].eq(1)
            & group["time_seconds"].ge(first_gt if pd.notna(first_gt) else 0),
            "time_seconds",
        ].min()
        duration_minutes = max(float(group["time_seconds"].max()) / 60.0, 1 / 60)
        video_rows.append(
            {
                "video": video,
                "ground_truth_positive_video": int(positive),
                "predicted_positive_video": int(predicted),
                "sampled_frames": len(group),
                "positive_sampled_frames": int(group["ground_truth_positive"].sum()),
                "false_positive_sampled_frames": int(
                    (
                        group["ground_truth_positive"].eq(0)
                        & group["predicted_positive"].eq(1)
                    ).sum()
                ),
                "first_detection_latency_seconds": (
                    float(first_detection_after_gt - first_gt)
                    if positive and pd.notna(first_detection_after_gt)
                    else None
                ),
                "false_alarm_frames_per_minute": (
                    float(group["predicted_positive"].sum()) / duration_minutes
                    if not positive
                    else None
                ),
            }
        )
    video_metrics = pd.DataFrame(video_rows)
    video_metrics.to_csv(video_metrics_path, index=False, encoding="utf-8")
    video_tp = int(
        (
            video_metrics["ground_truth_positive_video"].eq(1)
            & video_metrics["predicted_positive_video"].eq(1)
        ).sum()
    )
    video_fp = int(
        (
            video_metrics["ground_truth_positive_video"].eq(0)
            & video_metrics["predicted_positive_video"].eq(1)
        ).sum()
    )
    video_fn = int(
        (
            video_metrics["ground_truth_positive_video"].eq(1)
            & video_metrics["predicted_positive_video"].eq(0)
        ).sum()
    )
    video_tn = int(
        (
            video_metrics["ground_truth_positive_video"].eq(0)
            & video_metrics["predicted_positive_video"].eq(0)
        ).sum()
    )
    summary = {
        "evaluation": "FURG external sampled flame validation",
        "dataset_commit": audit["git_commit"],
        "dataset_license": audit["license"],
        "model_path": str(model_file),
        "device": str(device),
        "confidence_threshold": confidence,
        "iou_threshold": iou_threshold,
        "sampling_policy": f"deterministic {sample_fps:g} FPS per complete video",
        "threshold_selection": "Frozen D-Fire deployment threshold; no FURG tuning",
        "sampled_frames": len(frame_metrics),
        "frame_level": frame_summary,
        "object_level_fire_only": object_summary,
        "video_level": _binary_metrics(video_tp, video_fp, video_fn, video_tn),
        "latency_seconds_median": float(
            video_metrics["first_detection_latency_seconds"].dropna().median()
        ),
        "negative_video_false_alarm_frames_per_minute_mean": float(
            video_metrics["false_alarm_frames_per_minute"].dropna().mean()
        ),
        "inference_ms_per_frame_median": float(frame_metrics["inference_ms"].median()),
        "inference_ms_per_frame_p95": float(frame_metrics["inference_ms"].quantile(0.95)),
        "elapsed_seconds": time.perf_counter() - started,
        "site_validation_status": "not_completed_public_external_data_only",
        "scientific_boundary": (
            "FURG is a CC0 public non-stationary flame-video external test. It tests "
            "cross-dataset flame transfer and temporal false alarms, but it is not "
            "equipment-room validation and does not evaluate smoke localization."
        ),
        "outputs": {
            "audit": str(output_root / AUDIT_PATH.name),
            "frame_metrics": str(frame_metrics_path),
            "video_metrics": str(video_metrics_path),
            "report": str(output_root / REPORT_PATH.name),
        },
    }
    (output_root / SUMMARY_PATH.name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# FURG 公开视频外部验证",
        "",
        f"- 数据版本：`{audit['git_commit']}`，许可证 `{audit['license']}`",
        f"- 抽样：{summary['sampling_policy']}，共 {len(frame_metrics):,} 帧",
        f"- 帧级 F1：{frame_summary['f1']:.3f}",
        f"- 火焰框 AP50：{object_summary['ap50_101_point']:.3f}",
        f"- 视频级 F1：{summary['video_level']['f1']:.3f}",
        "",
        "## 科学边界",
        "",
        summary["scientific_boundary"],
        "",
    ]
    (output_root / REPORT_PATH.name).write_text("\n".join(lines), encoding="utf-8")
    return summary
