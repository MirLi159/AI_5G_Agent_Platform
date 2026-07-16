from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIRE_SMOKE_MODEL_PATH = PROJECT_ROOT / "models" / "fire_smoke_yolo11n.pt"
FIRE_SMOKE_AUDIT_PATH = PROJECT_ROOT / "reports" / "fire_smoke_dataset_audit.json"
FIRE_SMOKE_RAW_AUDIT_PATH = (
    PROJECT_ROOT / "reports" / "fire_smoke_dataset_raw_audit.json"
)
FIRE_SMOKE_CLEANING_PATH = (
    PROJECT_ROOT / "reports" / "fire_smoke_dataset_cleaning.json"
)
FIRE_SMOKE_TRAINING_PATH = PROJECT_ROOT / "reports" / "fire_smoke_training.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_CLASS_NAMES = {"fire", "smoke"}


def discover_dataset_yaml(root: str | Path) -> Path:
    source = Path(root)
    if source.is_file() and source.suffix.lower() in {".yaml", ".yml"}:
        return source.resolve()
    candidates = [
        path
        for name in ("data.yaml", "dataset.yaml", "data.yml", "dataset.yml")
        for path in source.rglob(name)
    ]
    if not candidates:
        raise FileNotFoundError(f"No YOLO dataset YAML found under: {source}")
    return min(candidates, key=lambda path: (len(path.parts), len(str(path)))).resolve()


def _class_names(config: dict[str, Any]) -> dict[int, str]:
    names = config.get("names")
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    raise ValueError("Dataset YAML must define class names as a list or mapping")


def _dataset_root(config: dict[str, Any], yaml_path: Path) -> Path:
    configured = Path(str(config.get("path", ".")))
    candidate = (
        configured.resolve()
        if configured.is_absolute()
        else (yaml_path.parent / configured).resolve()
    )
    if candidate.exists():
        return candidate

    # Public exports often retain a stale Kaggle/Colab absolute path. Rebase only
    # when every configured split can be found beside the dataset YAML.
    fallback = yaml_path.parent.resolve()
    split_entries = [config.get(split) for split in ("train", "val", "test")]
    split_entries = [entry for entry in split_entries if entry]
    if split_entries and all(
        all(
            (Path(str(value)) if Path(str(value)).is_absolute() else fallback / str(value)).exists()
            for value in (entry if isinstance(entry, list) else [entry])
        )
        for entry in split_entries
    ):
        return fallback
    return candidate


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jpeg_end_marker_missing(path: Path) -> bool:
    if path.suffix.lower() not in {".jpg", ".jpeg"} or path.stat().st_size < 2:
        return False
    with path.open("rb") as handle:
        handle.seek(-2, 2)
        return handle.read(2) != b"\xff\xd9"


def _image_is_readable(path: Path) -> bool:
    if cv2.imread(str(path)) is not None:
        return True
    if not _jpeg_end_marker_missing(path):
        return False
    try:
        # Some public JPEGs contain complete image data but omit the EOI marker.
        # Pillow can verify their structure; they remain warnings, not silent fixes.
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def _images_from_entry(entry: Any, dataset_root: Path) -> list[Path]:
    entries = entry if isinstance(entry, list) else [entry]
    images: list[Path] = []
    for value in entries:
        candidate = Path(str(value))
        candidate = candidate if candidate.is_absolute() else dataset_root / candidate
        if candidate.is_file() and candidate.suffix.lower() == ".txt":
            for line in candidate.read_text(encoding="utf-8").splitlines():
                item = Path(line.strip())
                if not item.is_absolute():
                    item = dataset_root / item
                if item.suffix.lower() in IMAGE_SUFFIXES:
                    images.append(item.resolve())
        elif candidate.is_dir():
            images.extend(
                path.resolve()
                for path in candidate.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        elif candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            images.append(candidate.resolve())
        else:
            raise FileNotFoundError(f"Dataset split path not found: {candidate}")
    return sorted(set(images))


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_indexes = [index for index, value in enumerate(parts) if value.lower() == "images"]
    if image_indexes:
        parts[image_indexes[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def _audit_label(
    label_path: Path,
    known_classes: set[int],
) -> tuple[Counter[int], int, int, list[str], list[str]]:
    counts: Counter[int] = Counter()
    invalid = 0
    out_of_frame = 0
    issues: list[str] = []
    warnings: list[str] = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return counts, invalid, out_of_frame, issues, warnings
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        values = line.split()
        if len(values) != 5:
            invalid += 1
            issues.append(f"{label_path}:{line_number}: expected 5 values")
            continue
        try:
            class_id = int(float(values[0]))
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError:
            invalid += 1
            issues.append(f"{label_path}:{line_number}: non-numeric label")
            continue
        valid_box = (
            class_id in known_classes
            and 0 <= x_center <= 1
            and 0 <= y_center <= 1
            and 0 < width <= 1
            and 0 < height <= 1
        )
        if not valid_box:
            invalid += 1
            issues.append(f"{label_path}:{line_number}: invalid class or box coordinates")
            continue
        extends_outside = (
            x_center - width / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center - height / 2 < -1e-6
            or y_center + height / 2 > 1 + 1e-6
        )
        if extends_outside:
            out_of_frame += 1
            warnings.append(
                f"{label_path}:{line_number}: box extends beyond image boundary"
            )
        counts[class_id] += 1
    return counts, invalid, out_of_frame, issues, warnings


def audit_fire_smoke_dataset(
    dataset: str | Path,
    *,
    verify_images: bool = True,
    output_path: str | Path = FIRE_SMOKE_AUDIT_PATH,
) -> dict[str, Any]:
    yaml_path = discover_dataset_yaml(dataset)
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = _class_names(config)
    normalized_names = {value.strip().lower() for value in names.values()}
    dataset_root = _dataset_root(config, yaml_path)
    split_reports: dict[str, Any] = {}
    all_names: dict[str, set[str]] = {}
    all_hashes: dict[str, dict[str, str]] = {}
    issue_examples: list[str] = []
    total_invalid_labels = 0
    total_out_of_frame_boxes = 0
    total_unreadable_images = 0
    total_truncated_jpegs = 0
    warning_examples: list[str] = []

    for split in ("train", "val", "test"):
        if split not in config or not config[split]:
            continue
        images = _images_from_entry(config[split], dataset_root)
        label_counts: Counter[int] = Counter()
        missing_labels = 0
        empty_labels = 0
        invalid_labels = 0
        out_of_frame_boxes = 0
        unreadable_images = 0
        truncated_jpegs = 0
        image_hashes: dict[str, str] = {}
        for image_path in images:
            label_path = _label_path(image_path)
            if not label_path.exists():
                missing_labels += 1
            elif label_path.stat().st_size == 0:
                empty_labels += 1
            counts, invalid, outside, issues, warnings = _audit_label(
                label_path,
                set(names),
            )
            label_counts.update(counts)
            invalid_labels += invalid
            out_of_frame_boxes += outside
            if len(issue_examples) < 25:
                issue_examples.extend(issues[: 25 - len(issue_examples)])
            if len(warning_examples) < 25:
                warning_examples.extend(
                    warnings[: 25 - len(warning_examples)]
                )
            missing_eoi = _jpeg_end_marker_missing(image_path)
            if verify_images and not _image_is_readable(image_path):
                unreadable_images += 1
            if missing_eoi and len(warning_examples) < 25:
                warning_examples.append(f"missing JPEG EOI marker: {image_path}")
            truncated_jpegs += int(missing_eoi)
            image_hashes[_file_sha256(image_path)] = image_path.name
        total_invalid_labels += invalid_labels
        total_out_of_frame_boxes += out_of_frame_boxes
        total_unreadable_images += unreadable_images
        total_truncated_jpegs += truncated_jpegs
        all_names[split] = {path.name.lower() for path in images}
        all_hashes[split] = image_hashes
        split_reports[split] = {
            "images": len(images),
            "labelled_images": len(images) - missing_labels - empty_labels,
            "negative_images": missing_labels + empty_labels,
            "missing_label_files": missing_labels,
            "empty_label_files": empty_labels,
            "bounding_boxes": {
                names[class_id]: int(label_counts[class_id]) for class_id in names
            },
            "invalid_label_rows": invalid_labels,
            "out_of_frame_box_rows": out_of_frame_boxes,
            "unreadable_images": unreadable_images,
            "jpeg_end_marker_missing": truncated_jpegs,
        }

    overlaps = {}
    content_overlaps = {}
    split_names = list(all_names)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = all_names[left] & all_names[right]
            overlaps[f"{left}_{right}"] = {
                "count": len(overlap),
                "examples": sorted(overlap)[:10],
            }
            shared_hashes = set(all_hashes[left]) & set(all_hashes[right])
            content_overlaps[f"{left}_{right}"] = {
                "count": len(shared_hashes),
                "examples": [
                    {
                        "sha256": digest,
                        left: all_hashes[left][digest],
                        right: all_hashes[right][digest],
                    }
                    for digest in sorted(shared_hashes)[:10]
                ],
            }

    missing_classes = sorted(REQUIRED_CLASS_NAMES - normalized_names)
    content_overlap_count = sum(
        item["count"] for item in content_overlaps.values()
    )
    status = "pass"
    if (
        missing_classes
        or total_invalid_labels
        or total_unreadable_images
        or content_overlap_count
    ):
        status = "fail"
    configured_root = Path(str(config.get("path", ".")))
    configured_root = (
        configured_root.resolve()
        if configured_root.is_absolute()
        else (yaml_path.parent / configured_root).resolve()
    )
    report = {
        "dataset": "D-Fire fire and smoke object detection",
        "source": "https://github.com/gaia-solutions-on-demand/DFireDataset",
        "license": "CC0-1.0",
        "yaml_path": str(yaml_path),
        "dataset_root": str(dataset_root),
        "configured_dataset_root": str(configured_root),
        "dataset_path_rebased": configured_root != dataset_root,
        "audited_at": datetime.now().astimezone().isoformat(),
        "class_names": names,
        "required_classes_missing": missing_classes,
        "splits": split_reports,
        "filename_overlap": overlaps,
        "content_hash_overlap": content_overlaps,
        "invalid_label_rows": total_invalid_labels,
        "out_of_frame_box_rows": total_out_of_frame_boxes,
        "unreadable_images": total_unreadable_images,
        "jpeg_end_marker_missing": total_truncated_jpegs,
        "issue_examples": issue_examples,
        "warning_examples": warning_examples,
        "quality_status": status,
        "quality_warnings": (
            [
                "Some decodable JPEGs lack an end marker; training may repair "
                "only the isolated derived copies."
            ]
            if total_truncated_jpegs
            else []
        ),
        "negative_image_policy": (
            "Missing or empty label files are treated as deliberate background images, "
            "not discarded as annotation errors."
        ),
        "deployment_boundary": (
            "A public-dataset score does not establish accuracy on a specific equipment "
            "room camera. Site images and alarm-linked labels remain required."
        ),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _sanitize_label_line(
    line: str,
    known_classes: set[int],
) -> tuple[str | None, bool]:
    values = line.split()
    if len(values) != 5:
        return None, False
    try:
        class_id = int(float(values[0]))
        x_center, y_center, width, height = map(float, values[1:])
    except ValueError:
        return None, False
    if (
        class_id not in known_classes
        or not 0 <= x_center <= 1
        or not 0 <= y_center <= 1
        or not 0 < width <= 1
        or not 0 < height <= 1
    ):
        return None, False

    left = max(0.0, x_center - width / 2)
    right = min(1.0, x_center + width / 2)
    top = max(0.0, y_center - height / 2)
    bottom = min(1.0, y_center + height / 2)
    clipped = (
        abs(left - (x_center - width / 2)) > 1e-9
        or abs(right - (x_center + width / 2)) > 1e-9
        or abs(top - (y_center - height / 2)) > 1e-9
        or abs(bottom - (y_center + height / 2)) > 1e-9
    )
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None, clipped
    x_center = (left + right) / 2
    y_center = (top + bottom) / 2
    return (
        f"{class_id} {x_center:.10g} {y_center:.10g} "
        f"{width:.10g} {height:.10g}",
        clipped,
    )


def prepare_fire_smoke_dataset(
    dataset: str | Path,
    *,
    destination: str | Path | None = None,
    max_drop_fraction: float = 0.005,
    raw_audit: dict[str, Any] | None = None,
    raw_audit_output_path: str | Path = FIRE_SMOKE_RAW_AUDIT_PATH,
    cleaning_output_path: str | Path = FIRE_SMOKE_CLEANING_PATH,
) -> dict[str, Any]:
    """Create an auditable derived dataset without modifying downloaded data."""
    yaml_path = discover_dataset_yaml(dataset)
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = _class_names(config)
    source_root = _dataset_root(config, yaml_path)
    audit = raw_audit or audit_fire_smoke_dataset(
        yaml_path,
        output_path=raw_audit_output_path,
    )
    content_overlap_count = sum(
        item["count"] for item in audit["content_hash_overlap"].values()
    )
    if (
        audit["required_classes_missing"]
        or audit["unreadable_images"]
        or content_overlap_count
    ):
        raise ValueError(
            "Dataset has missing classes, unreadable images, or split leakage; "
            "automatic label cleaning is not allowed"
        )

    destination_root = (
        Path(destination)
        if destination is not None
        else source_root.with_name(f"{source_root.name}_ai5g_clean")
    ).resolve()
    dropped_rows = 0
    clipped_rows = 0
    retained_rows = 0
    image_count = 0
    split_paths: dict[str, str] = {}

    for split in ("train", "val", "test"):
        if split not in config or not config[split]:
            continue
        images = _images_from_entry(config[split], source_root)
        target_image_parents: set[Path] = set()
        for image_path in images:
            relative = image_path.relative_to(source_root)
            target_image = destination_root / relative
            target_image.parent.mkdir(parents=True, exist_ok=True)
            target_image_parents.add(target_image.parent)
            if target_image.exists():
                target_image.unlink()
            shutil.copy2(image_path, target_image)

            source_label = _label_path(image_path)
            target_label = _label_path(target_image)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            cleaned_lines: list[str] = []
            if source_label.exists():
                for line in source_label.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).splitlines():
                    cleaned, clipped = _sanitize_label_line(line, set(names))
                    if cleaned is None:
                        dropped_rows += 1
                        continue
                    cleaned_lines.append(cleaned)
                    retained_rows += 1
                    clipped_rows += int(clipped)
                target_label.write_text(
                    "\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""),
                    encoding="utf-8",
                )
            image_count += 1

        if len(target_image_parents) != 1:
            raise ValueError(
                f"Split {split!r} spans multiple image directories; "
                "provide a normalized dataset YAML"
            )
        split_directory = next(iter(target_image_parents))
        split_paths[split] = Path(
            os.path.relpath(split_directory, destination_root)
        ).as_posix()

    total_rows = retained_rows + dropped_rows
    drop_fraction = dropped_rows / total_rows if total_rows else 0.0
    if drop_fraction > max_drop_fraction:
        raise ValueError(
            f"Label cleaning would drop {drop_fraction:.2%} of boxes, "
            f"above the {max_drop_fraction:.2%} safety limit"
        )

    clean_config = dict(config)
    clean_config["path"] = str(destination_root)
    clean_config.update(split_paths)
    clean_yaml = destination_root / "data.yaml"
    destination_root.mkdir(parents=True, exist_ok=True)
    clean_yaml.write_text(
        yaml.safe_dump(clean_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    report = {
        "source_yaml": str(yaml_path),
        "source_dataset_root": str(source_root),
        "clean_dataset_root": str(destination_root),
        "clean_yaml": str(clean_yaml),
        "images_copied": image_count,
        "label_rows_retained": retained_rows,
        "label_rows_dropped": dropped_rows,
        "label_rows_clipped": clipped_rows,
        "drop_fraction": drop_fraction,
        "max_drop_fraction": max_drop_fraction,
        "raw_data_modified": False,
        "image_isolation": (
            "Images are copied, not hard-linked, because training libraries may "
            "repair JPEG end markers in place."
        ),
        "policy": (
            "Invalid zero/non-numeric/out-of-range boxes are dropped; valid YOLO "
            "boxes extending beyond image bounds are clipped to [0, 1]."
        ),
    }
    cleaning_destination = Path(cleaning_output_path)
    cleaning_destination.parent.mkdir(parents=True, exist_ok=True)
    cleaning_destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _metric(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _completed_epochs(run_directory: Path) -> int:
    results_path = run_directory / "results.csv"
    if not results_path.exists():
        return 0
    with results_path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for row in csv.DictReader(handle) if row.get("epoch"))


def _per_class_metrics(validation: Any) -> dict[str, dict[str, float | None]]:
    box = validation.box
    class_indices = getattr(box, "ap_class_index", range(len(box.p)))
    indices = class_indices.tolist() if hasattr(class_indices, "tolist") else list(class_indices)
    result: dict[str, dict[str, float | None]] = {}
    for position, class_id in enumerate(indices):
        name = str(validation.names[int(class_id)])
        result[name] = {
            "precision": _metric(box.p[position]),
            "recall": _metric(box.r[position]),
            "map50": _metric(box.ap50[position]),
            "map50_95": _metric(box.ap[position]),
        }
    return result


def finalize_fire_smoke_checkpoint(
    dataset: str | Path,
    run_directory: str | Path,
    *,
    epochs_requested: int = 50,
    time_hours: float | None = None,
    image_size: int = 640,
    batch: int = 8,
    workers: int = 0,
    base_model: str | Path = PROJECT_ROOT / "models" / "yolo11n.pt",
    interruption_reason: str | None = None,
    training_status: str | None = None,
    previous_epochs_completed: int = 0,
) -> dict[str, Any]:
    if not FIRE_SMOKE_AUDIT_PATH.exists():
        raise FileNotFoundError(f"Cached dataset audit not found: {FIRE_SMOKE_AUDIT_PATH}")
    audit = json.loads(FIRE_SMOKE_AUDIT_PATH.read_text(encoding="utf-8"))
    requested_yaml = discover_dataset_yaml(dataset)
    requested_config = yaml.safe_load(requested_yaml.read_text(encoding="utf-8")) or {}
    requested_root = _dataset_root(requested_config, requested_yaml)
    if (
        audit.get("quality_status") != "pass"
        or Path(audit["dataset_root"]).resolve() != requested_root.resolve()
    ):
        raise ValueError("Cached audit is not a passing report for the requested dataset")

    raw_audit = (
        json.loads(FIRE_SMOKE_RAW_AUDIT_PATH.read_text(encoding="utf-8"))
        if FIRE_SMOKE_RAW_AUDIT_PATH.exists()
        else audit
    )
    cleaning = (
        json.loads(FIRE_SMOKE_CLEANING_PATH.read_text(encoding="utf-8"))
        if FIRE_SMOKE_CLEANING_PATH.exists()
        else None
    )
    runtime_config = yaml.safe_load(Path(audit["yaml_path"]).read_text(encoding="utf-8")) or {}
    runtime_config["path"] = audit["dataset_root"]
    yaml_path = Path(audit["dataset_root"]) / "ai5g_data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    run_path = Path(run_directory).resolve()
    best_path = run_path / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Ultralytics best.pt not found in {run_path}")
    FIRE_SMOKE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, FIRE_SMOKE_MODEL_PATH)

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    split = "test" if "test" in audit["splits"] else "val"
    validation = YOLO(str(FIRE_SMOKE_MODEL_PATH)).val(
        data=str(yaml_path),
        split=split,
        imgsz=image_size,
        batch=batch,
        workers=workers,
        device=device,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "fire_smoke"),
        name="test_evaluation",
        exist_ok=True,
    )
    box = validation.box
    summary = {
        "model_path": str(FIRE_SMOKE_MODEL_PATH),
        "base_model": str(base_model),
        "dataset_yaml": str(yaml_path),
        "dataset_source": audit["source"],
        "dataset_license": audit["license"],
        "source_dataset_root": (
            cleaning["source_dataset_root"] if cleaning else raw_audit["dataset_root"]
        ),
        "cleaned_dataset_root": cleaning["clean_dataset_root"] if cleaning else None,
        "label_cleaning": cleaning,
        "evaluation_split": split,
        "precision": _metric(getattr(box, "mp", None)),
        "recall": _metric(getattr(box, "mr", None)),
        "map50": _metric(getattr(box, "map50", None)),
        "map50_95": _metric(getattr(box, "map", None)),
        "per_class": _per_class_metrics(validation),
        "epochs_requested": epochs_requested,
        "stage_epochs_completed": _completed_epochs(run_path),
        "previous_epochs_completed": previous_epochs_completed,
        "epochs_completed": previous_epochs_completed + _completed_epochs(run_path),
        "time_limit_hours": time_hours,
        "image_size": image_size,
        "batch": batch,
        "workers": workers,
        "audit_reused": True,
        "device": torch.cuda.get_device_name(0) if device == 0 else "CPU",
        "run_directory": str(run_path),
        "training_status": training_status
        or (
            "checkpoint_finalized_after_interruption"
            if interruption_reason
            else "checkpoint_finalized"
        ),
        "interruption_reason": interruption_reason,
        "trained_at": datetime.now().astimezone().isoformat(),
        "site_validation_status": "not_started",
        "scientific_note": (
            "Metrics are from the public D-Fire split. They must not be presented as "
            "equipment-room performance until site-specific external validation exists."
        ),
    }
    FIRE_SMOKE_TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIRE_SMOKE_TRAINING_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def fine_tune_fire_smoke_training(
    dataset: str | Path,
    checkpoint: str | Path,
    *,
    time_hours: float = 0.5,
    image_size: int = 640,
    batch: int = 8,
    workers: int = 0,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Fine-tune checkpoint not found: {checkpoint_path}")
    if time_hours <= 0:
        raise ValueError("Fine-tune time limit must be positive")

    source_yaml = discover_dataset_yaml(dataset)
    runtime_config = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    runtime_config["path"] = str(_dataset_root(runtime_config, source_yaml))
    yaml_path = Path(runtime_config["path"]) / "ai5g_data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    previous_epochs = 0
    if FIRE_SMOKE_TRAINING_PATH.exists():
        previous_report = json.loads(
            FIRE_SMOKE_TRAINING_PATH.read_text(encoding="utf-8")
        )
        previous_epochs = int(previous_report.get("epochs_completed", 0))

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(checkpoint_path))
    train_result = model.train(
        data=str(yaml_path),
        epochs=50,
        time=time_hours,
        imgsz=image_size,
        batch=batch,
        workers=workers,
        device=device,
        project=str(PROJECT_ROOT / "runs" / "fire_smoke"),
        name="fire_smoke_yolo11n_stage2",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=1.0,
        mosaic=0.0,
        close_mosaic=0,
        cache=False,
        seed=42,
        deterministic=True,
        patience=10,
        amp=True,
        val=True,
        plots=True,
    )
    return finalize_fire_smoke_checkpoint(
        dataset,
        Path(train_result.save_dir),
        epochs_requested=50,
        time_hours=time_hours,
        image_size=image_size,
        batch=batch,
        workers=workers,
        base_model=checkpoint_path,
        training_status="stage2_time_limited_completed",
        previous_epochs_completed=previous_epochs,
    )


def train_fire_smoke_model(
    dataset: str | Path,
    *,
    epochs: int = 50,
    time_hours: float | None = None,
    image_size: int = 640,
    batch: int = 8,
    workers: int = 0,
    base_model: str | Path = PROJECT_ROOT / "models" / "yolo11n.pt",
    reuse_audit: bool = False,
) -> dict[str, Any]:
    if reuse_audit:
        if not FIRE_SMOKE_AUDIT_PATH.exists():
            raise FileNotFoundError(
                f"Cached dataset audit not found: {FIRE_SMOKE_AUDIT_PATH}"
            )
        audit = json.loads(FIRE_SMOKE_AUDIT_PATH.read_text(encoding="utf-8"))
        requested_yaml = discover_dataset_yaml(dataset)
        requested_config = yaml.safe_load(
            requested_yaml.read_text(encoding="utf-8")
        ) or {}
        requested_root = _dataset_root(requested_config, requested_yaml)
        if (
            audit.get("quality_status") != "pass"
            or Path(audit["dataset_root"]).resolve() != requested_root.resolve()
        ):
            raise ValueError(
                "Cached audit is not a passing report for the requested dataset"
            )
        raw_audit = (
            json.loads(FIRE_SMOKE_RAW_AUDIT_PATH.read_text(encoding="utf-8"))
            if FIRE_SMOKE_RAW_AUDIT_PATH.exists()
            else audit
        )
        cleaning = (
            json.loads(FIRE_SMOKE_CLEANING_PATH.read_text(encoding="utf-8"))
            if FIRE_SMOKE_CLEANING_PATH.exists()
            else None
        )
    else:
        raw_audit = audit_fire_smoke_dataset(
            dataset,
            output_path=FIRE_SMOKE_RAW_AUDIT_PATH,
        )
        cleaning: dict[str, Any] | None = None
        if (
            raw_audit["quality_status"] != "pass"
            or raw_audit["out_of_frame_box_rows"]
        ):
            cleaning = prepare_fire_smoke_dataset(
                dataset,
                raw_audit=raw_audit,
            )
            dataset = cleaning["clean_yaml"]
            audit = audit_fire_smoke_dataset(dataset)
        else:
            audit = raw_audit
            shutil.copy2(FIRE_SMOKE_RAW_AUDIT_PATH, FIRE_SMOKE_AUDIT_PATH)
    if audit["quality_status"] != "pass":
        raise ValueError(f"Fire/smoke dataset audit failed: {FIRE_SMOKE_AUDIT_PATH}")
    source_yaml_path = Path(audit["yaml_path"])
    runtime_config = yaml.safe_load(
        source_yaml_path.read_text(encoding="utf-8")
    ) or {}
    runtime_config["path"] = audit["dataset_root"]
    yaml_path = Path(audit["dataset_root"]) / "ai5g_data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    run_name = "fire_smoke_yolo11n"
    model = YOLO(str(base_model))
    train_result = model.train(
        data=str(yaml_path),
        epochs=epochs,
        time=time_hours,
        imgsz=image_size,
        batch=batch,
        workers=workers,
        device=device,
        project=str(PROJECT_ROOT / "runs" / "fire_smoke"),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        seed=42,
        deterministic=True,
        patience=15,
        amp=True,
        plots=True,
    )
    run_directory = Path(train_result.save_dir)
    best_path = run_directory / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Ultralytics did not create best.pt in {run_directory}")
    FIRE_SMOKE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, FIRE_SMOKE_MODEL_PATH)

    split = "test" if "test" in audit["splits"] else "val"
    validation = YOLO(str(FIRE_SMOKE_MODEL_PATH)).val(
        data=str(yaml_path),
        split=split,
        imgsz=image_size,
        batch=batch,
        workers=workers,
        device=device,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "fire_smoke"),
        name="test_evaluation",
        exist_ok=True,
    )
    box = validation.box
    summary = {
        "model_path": str(FIRE_SMOKE_MODEL_PATH),
        "base_model": str(base_model),
        "dataset_yaml": str(yaml_path),
        "dataset_source": audit["source"],
        "dataset_license": audit["license"],
        "source_dataset_root": (
            cleaning["source_dataset_root"] if cleaning else raw_audit["dataset_root"]
        ),
        "cleaned_dataset_root": (
            cleaning["clean_dataset_root"] if cleaning else None
        ),
        "label_cleaning": cleaning,
        "evaluation_split": split,
        "precision": _metric(getattr(box, "mp", None)),
        "recall": _metric(getattr(box, "mr", None)),
        "map50": _metric(getattr(box, "map50", None)),
        "map50_95": _metric(getattr(box, "map", None)),
        "per_class": _per_class_metrics(validation),
        "epochs_requested": epochs,
        "epochs_completed": _completed_epochs(run_directory),
        "time_limit_hours": time_hours,
        "image_size": image_size,
        "batch": batch,
        "workers": workers,
        "audit_reused": reuse_audit,
        "device": torch.cuda.get_device_name(0) if device == 0 else "CPU",
        "run_directory": str(run_directory),
        "training_status": "completed",
        "interruption_reason": None,
        "trained_at": datetime.now().astimezone().isoformat(),
        "site_validation_status": "not_started",
        "scientific_note": (
            "Metrics are from the public D-Fire split. They must not be presented as "
            "equipment-room performance until site-specific external validation exists."
        ),
    }
    FIRE_SMOKE_TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIRE_SMOKE_TRAINING_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
