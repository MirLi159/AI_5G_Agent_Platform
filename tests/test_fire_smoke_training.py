from pathlib import Path

import cv2
import numpy as np
import yaml

from src.fire_smoke_training import (
    audit_fire_smoke_dataset,
    prepare_fire_smoke_dataset,
)


def _build_dataset(root: Path, invalid: bool = False) -> Path:
    for pixel_value, split in zip(
        (80, 100, 120),
        ("train", "val", "test"),
        strict=True,
    ):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        cv2.imwrite(
            str(image_dir / f"{split}.jpg"),
            np.full((80, 120, 3), pixel_value, dtype=np.uint8),
        )
        label = "0 0.5 0.5 0.4 0.4\n"
        if invalid and split == "train":
            label = "0 1.2 0.5 0.4 0.4\n"
        (label_dir / f"{split}.txt").write_text(label, encoding="utf-8")
    config = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "fire", 1: "smoke"},
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return yaml_path


def test_fire_smoke_dataset_audit_accepts_valid_yolo_data(tmp_path: Path) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset")
    report = audit_fire_smoke_dataset(
        yaml_path, output_path=tmp_path / "audit.json"
    )

    assert report["quality_status"] == "pass"
    assert report["splits"]["train"]["images"] == 1
    assert report["splits"]["train"]["bounding_boxes"]["fire"] == 1


def test_fire_smoke_dataset_audit_rejects_invalid_boxes(tmp_path: Path) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset", invalid=True)
    report = audit_fire_smoke_dataset(
        yaml_path, output_path=tmp_path / "audit.json"
    )

    assert report["quality_status"] == "fail"
    assert report["invalid_label_rows"] == 1


def test_fire_smoke_dataset_audit_rebases_stale_export_path(
    tmp_path: Path,
) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    config["path"] = "Z:/missing/kaggle/export"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    report = audit_fire_smoke_dataset(
        yaml_path,
        output_path=tmp_path / "audit.json",
    )

    assert report["quality_status"] == "pass"
    assert report["dataset_path_rebased"] is True
    assert Path(report["dataset_root"]) == yaml_path.parent.resolve()


def test_fire_smoke_cleaning_clips_and_drops_without_changing_raw_data(
    tmp_path: Path,
) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset")
    train_label = yaml_path.parent / "labels" / "train" / "train.txt"
    val_label = yaml_path.parent / "labels" / "val" / "val.txt"
    train_label.write_text("0 0.95 0.5 0.2 0.2\n", encoding="utf-8")
    val_label.write_text("0 0.5 0.5 0.0 0.0\n", encoding="utf-8")

    cleaning = prepare_fire_smoke_dataset(
        yaml_path,
        destination=tmp_path / "clean",
        max_drop_fraction=0.5,
        raw_audit_output_path=tmp_path / "raw-audit.json",
        cleaning_output_path=tmp_path / "cleaning.json",
    )
    clean_audit = audit_fire_smoke_dataset(
        cleaning["clean_yaml"],
        output_path=tmp_path / "clean-audit.json",
    )

    assert cleaning["label_rows_clipped"] == 1
    assert cleaning["label_rows_dropped"] == 1
    assert cleaning["raw_data_modified"] is False
    assert clean_audit["quality_status"] == "pass"
    assert clean_audit["out_of_frame_box_rows"] == 0
    assert "0.95" in train_label.read_text(encoding="utf-8")


def test_fire_smoke_audit_reports_decodable_jpeg_without_end_marker(
    tmp_path: Path,
) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset")
    image_path = yaml_path.parent / "images" / "train" / "train.jpg"
    # Removing one EOI byte remains decodable in OpenCV while still exercising
    # the missing-marker warning path across supported OpenCV builds.
    image_path.write_bytes(image_path.read_bytes()[:-1])

    report = audit_fire_smoke_dataset(
        yaml_path,
        output_path=tmp_path / "audit.json",
    )

    assert report["quality_status"] == "pass"
    assert report["jpeg_end_marker_missing"] == 1
    assert report["quality_warnings"]
    assert "train.jpg" in "\n".join(report["warning_examples"])


def test_fire_smoke_audit_rejects_unreadable_image(tmp_path: Path) -> None:
    yaml_path = _build_dataset(tmp_path / "dataset")
    image_path = yaml_path.parent / "images" / "train" / "train.jpg"
    image_path.write_bytes(b"not-a-jpeg")

    report = audit_fire_smoke_dataset(
        yaml_path,
        output_path=tmp_path / "audit.json",
    )

    assert report["quality_status"] == "fail"
    assert report["unreadable_images"] == 1
