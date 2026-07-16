import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL_ROOT = Path(r"D:\Codex\work\spotlight_full")
DATA_QUALITY_PATH = PROJECT_ROOT / "reports" / "model_b1_full_data_quality.json"
RUN_QUALITY_PATH = PROJECT_ROOT / "reports" / "model_b1_run_quality.csv"
UI_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "spotlight_ui_sample.csv"

SOURCE_CLASSES = ["platform", "radio", "network", "mixed"]
METADATA_COLUMNS = {
    "timestamp",
    "label",
    "source_label",
    "scenario",
    "run_id",
    "run_kind",
    "binary_split",
    "source_split",
}


def resolve_full_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("AI5G_SPOTLIGHT_FULL_ROOT", DEFAULT_FULL_ROOT))
    if not (root / "Anomaly").is_dir() or not (root / "Baseline").is_dir():
        raise FileNotFoundError(
            f"SpotLight full dataset is incomplete: {root}. "
            "Run scripts/download_spotlight_full.py first."
        )
    return root


def _source_from_path(path: Path) -> str:
    upper_parts = {part.upper() for part in path.parts}
    if "MIXED" in upper_parts or "MIXED_SHORT" in upper_parts:
        return "mixed"
    if "NETWORK" in upper_parts:
        return "network"
    if "RADIO" in upper_parts:
        return "radio"
    if "MAC" in upper_parts or "PDCP" in upper_parts:
        return "platform"
    raise ValueError(f"Unknown SpotLight anomaly source for {path}")


def discover_spotlight_runs(root: str | Path | None = None) -> list[dict]:
    dataset_root = resolve_full_root(root)
    runs = []
    anomaly_root = dataset_root / "Anomaly"
    for platform_path in sorted(anomaly_root.rglob("platform.csv")):
        radio_path = platform_path.with_name("radio.csv")
        if not radio_path.exists():
            raise FileNotFoundError(f"Missing paired radio.csv: {radio_path}")
        relative = platform_path.parent.relative_to(anomaly_root).as_posix()
        runs.append(
            {
                "run_id": f"anomaly/{relative}",
                "run_kind": "anomaly",
                "scenario": _source_from_path(platform_path.parent),
                "platform_path": platform_path,
                "radio_path": radio_path,
            }
        )

    baseline_root = dataset_root / "Baseline"
    for archive_path in sorted(baseline_root.rglob("*.zip")):
        relative = archive_path.relative_to(baseline_root).as_posix()
        runs.append(
            {
                "run_id": f"baseline/{relative}",
                "run_kind": "baseline",
                "scenario": "normal",
                "archive_path": archive_path,
            }
        )
    return runs


def _safe_feature_name(value: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", "_", str(value))


def _clean_modality(
    raw: pd.DataFrame,
    prefix: str,
) -> tuple[pd.DataFrame, dict]:
    if "timestamp" not in raw or "anomaly" not in raw:
        raise ValueError(f"SpotLight {prefix} data requires timestamp and anomaly")

    timestamp = pd.to_datetime(raw["timestamp"], errors="coerce").astype(
        "datetime64[ns]"
    )
    label = pd.to_numeric(raw["anomaly"], errors="coerce")
    valid_timestamp = timestamp.notna()
    valid_label = label.isin([0, 1])
    feature_columns = [
        name
        for name in raw.columns
        if name not in {"timestamp", "anomaly"}
        and not str(name).lower().startswith("unnamed:")
    ]
    features = raw.loc[valid_timestamp, feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    features = features.astype("float32")
    features.columns = [
        f"{prefix}__{_safe_feature_name(name)}" for name in feature_columns
    ]
    clean = pd.concat(
        [
            timestamp.loc[valid_timestamp].rename("timestamp").reset_index(drop=True),
            label.loc[valid_timestamp].rename(f"{prefix}_label").reset_index(drop=True),
            features.reset_index(drop=True),
        ],
        axis=1,
    ).sort_values("timestamp")
    duplicate_timestamps = int(clean["timestamp"].duplicated().sum())
    if duplicate_timestamps:
        clean = clean.drop_duplicates("timestamp", keep="last")
    clean[f"{prefix}_matched"] = np.int8(1)
    audit = {
        "rows": int(len(raw)),
        "columns": int(len(raw.columns)),
        "invalid_timestamp_rows": int((~valid_timestamp).sum()),
        "invalid_label_rows": int((~valid_label).sum()),
        "duplicate_timestamps": duplicate_timestamps,
        "positive_rows": int(label.eq(1).sum()),
        "negative_rows": int(label.eq(0).sum()),
        "feature_count": len(feature_columns),
        "mean_missing_rate": float(features.isna().mean().mean()),
    }
    return clean.reset_index(drop=True), audit


def _load_raw_pair(run: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if run["run_kind"] == "anomaly":
        return (
            pd.read_csv(run["platform_path"], low_memory=False),
            pd.read_csv(run["radio_path"], low_memory=False),
        )
    with zipfile.ZipFile(run["archive_path"]) as archive:
        names = set(archive.namelist())
        if not {"platform.csv", "radio.csv"}.issubset(names):
            raise ValueError(f"Baseline archive is incomplete: {run['archive_path']}")
        with archive.open("platform.csv") as platform_file:
            platform = pd.read_csv(platform_file, low_memory=False)
        with archive.open("radio.csv") as radio_file:
            radio = pd.read_csv(radio_file, low_memory=False)
    return platform, radio


def prepare_spotlight_run(run: dict) -> tuple[pd.DataFrame, dict]:
    raw_platform, raw_radio = _load_raw_pair(run)
    platform, platform_audit = _clean_modality(raw_platform, "platform")
    radio, radio_audit = _clean_modality(raw_radio, "radio")
    merged = pd.merge_asof(
        platform,
        radio,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=1),
    )
    matched = merged["radio_matched"].eq(1)
    both_labels = merged["platform_label"].isin([0, 1]) & merged[
        "radio_label"
    ].isin([0, 1])
    label_disagreements = int(
        (
            both_labels
            & merged["platform_label"].ne(merged["radio_label"])
        ).sum()
    )
    merged_label = merged[["platform_label", "radio_label"]].max(axis=1)
    valid_labels = merged_label.isin([0, 1])
    merged = merged.loc[valid_labels].copy()
    merged["label"] = merged_label.loc[valid_labels].astype("int8")
    merged["quality__radio_matched"] = (
        merged["radio_matched"].eq(1).astype("float32")
    )
    merged["source_label"] = np.where(
        merged["label"].eq(1), run["scenario"], "normal"
    )
    merged["scenario"] = run["scenario"]
    merged["run_id"] = run["run_id"]
    merged["run_kind"] = run["run_kind"]
    merged = merged.drop(
        columns=[
            "platform_label",
            "radio_label",
            "platform_matched",
            "radio_matched",
        ]
    )
    audit = {
        "run_id": run["run_id"],
        "run_kind": run["run_kind"],
        "scenario": run["scenario"],
        "merged_rows": int(len(merged)),
        "merged_positive_rows": int(merged["label"].sum()),
        "radio_match_rate": float(matched.mean()),
        "aligned_label_rows": int(both_labels.sum()),
        "aligned_label_disagreements": label_disagreements,
        "aligned_label_disagreement_rate": (
            float(label_disagreements / both_labels.sum())
            if both_labels.any()
            else 0.0
        ),
        **{f"platform_{key}": value for key, value in platform_audit.items()},
        **{f"radio_{key}": value for key, value in radio_audit.items()},
    }
    return merged.reset_index(drop=True), audit


def _binary_test_runs(runs: list[dict]) -> set[str]:
    anomaly_by_source = {
        source: sorted(
            run["run_id"]
            for run in runs
            if run["run_kind"] == "anomaly" and run["scenario"] == source
        )
        for source in SOURCE_CLASSES
    }
    selected = set()
    for source, run_ids in anomaly_by_source.items():
        if source in {"radio", "network"}:
            selected.update(run_ids)
        elif source == "platform" and run_ids:
            selected.add(run_ids[-1])
        elif source == "mixed":
            selected.update(run_ids[2::4])

    baseline_by_load: dict[str, list[str]] = {}
    for run in runs:
        if run["run_kind"] != "baseline":
            continue
        load = Path(run["run_id"]).parts[1]
        baseline_by_load.setdefault(load, []).append(run["run_id"])
    for run_ids in baseline_by_load.values():
        selected.update(sorted(run_ids)[::5])
    return selected


def _source_test_runs(runs: list[dict]) -> set[str]:
    selected = set()
    for source in ["platform", "mixed"]:
        run_ids = sorted(
            run["run_id"]
            for run in runs
            if run["run_kind"] == "anomaly" and run["scenario"] == source
        )
        if run_ids:
            selected.add(run_ids[0])
    return selected


def prepare_full_spotlight_dataset(
    root: str | Path | None = None,
    minimum_coverage: float = 0.70,
) -> tuple[pd.DataFrame, list[str], dict]:
    runs = discover_spotlight_runs(root)
    if len(runs) != 73:
        raise ValueError(f"Expected 73 SpotLight runs, found {len(runs)}")

    frames = []
    run_audits = []
    for index, run in enumerate(runs, start=1):
        frame, audit = prepare_spotlight_run(run)
        frames.append(frame)
        run_audits.append(audit)
        print(f"Prepared SpotLight run {index}/{len(runs)}: {run['run_id']}")

    data = pd.concat(frames, ignore_index=True, sort=False)
    binary_test_runs = _binary_test_runs(runs)
    source_test_runs = _source_test_runs(runs)
    data["binary_split"] = np.where(
        data["run_id"].isin(binary_test_runs), "test", "train"
    )
    data["source_split"] = np.where(
        data["run_id"].isin(source_test_runs), "test", "train"
    )
    feature_candidates = [
        name
        for name in data.columns
        if name.startswith(("platform__", "radio__", "quality__"))
    ]
    training = data.loc[data["binary_split"].eq("train"), feature_candidates]
    coverage = training.notna().mean()
    selected = coverage[coverage.ge(minimum_coverage)].index.tolist()
    selected = [name for name in selected if training[name].nunique(dropna=True) > 1]
    if not selected:
        raise ValueError("No SpotLight features remain after training-only selection")

    data = data[["timestamp", *selected, *sorted(METADATA_COLUMNS - {"timestamp"})]]
    run_quality = pd.DataFrame(run_audits)
    RUN_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    UI_SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    run_quality.to_csv(RUN_QUALITY_PATH, index=False, encoding="utf-8")

    sample_parts = []
    for label in [0, 1]:
        candidates = data.loc[data["binary_split"].eq("test") & data["label"].eq(label)]
        sample_parts.append(candidates.sample(min(250, len(candidates)), random_state=42))
    ui_sample = pd.concat(sample_parts).sort_values("timestamp")
    ui_sample.to_csv(UI_SAMPLE_PATH, index=False, encoding="utf-8")

    source_run_counts = {
        source: int(
            sum(
                run["run_kind"] == "anomaly" and run["scenario"] == source
                for run in runs
            )
        )
        for source in SOURCE_CLASSES
    }
    scenario_quality = (
        run_quality.groupby("scenario", dropna=False)
        .agg(
            runs=("run_id", "nunique"),
            rows=("merged_rows", "sum"),
            positive_rows=("merged_positive_rows", "sum"),
            invalid_platform_timestamps=("platform_invalid_timestamp_rows", "sum"),
            invalid_radio_timestamps=("radio_invalid_timestamp_rows", "sum"),
            invalid_platform_labels=("platform_invalid_label_rows", "sum"),
            invalid_radio_labels=("radio_invalid_label_rows", "sum"),
            duplicate_platform_timestamps=("platform_duplicate_timestamps", "sum"),
            duplicate_radio_timestamps=("radio_duplicate_timestamps", "sum"),
            minimum_radio_match_rate=("radio_match_rate", "min"),
            label_boundary_disagreements=("aligned_label_disagreements", "sum"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    manifest_path = resolve_full_root(root) / "manifest.sha256.json"
    audit = {
        "dataset": "SpotLight official complete dataset",
        "official_repository": "https://github.com/netsys-edinburgh/SpotLight",
        "dataset_root": str(resolve_full_root(root)),
        "runs": len(runs),
        "anomaly_runs": int(sum(run["run_kind"] == "anomaly" for run in runs)),
        "baseline_runs": int(sum(run["run_kind"] == "baseline" for run in runs)),
        "source_run_counts": source_run_counts,
        "scenario_quality": scenario_quality,
        "rows": len(data),
        "positive_rows": int(data["label"].sum()),
        "negative_rows": int(data["label"].eq(0).sum()),
        "selected_feature_count": len(selected),
        "platform_feature_count": sum(name.startswith("platform__") for name in selected),
        "radio_feature_count": sum(name.startswith("radio__") for name in selected),
        "quality_feature_count": sum(name.startswith("quality__") for name in selected),
        "minimum_training_coverage": minimum_coverage,
        "binary_train_runs": int(data.loc[data["binary_split"].eq("train"), "run_id"].nunique()),
        "binary_test_runs": int(data.loc[data["binary_split"].eq("test"), "run_id"].nunique()),
        "binary_run_overlap": sorted(
            set(data.loc[data["binary_split"].eq("train"), "run_id"])
            & set(data.loc[data["binary_split"].eq("test"), "run_id"])
        ),
        "source_train_runs": int(
            data.loc[data["source_split"].eq("train") & data["label"].eq(1), "run_id"].nunique()
        ),
        "source_test_runs": int(
            data.loc[data["source_split"].eq("test") & data["label"].eq(1), "run_id"].nunique()
        ),
        "source_evaluation_boundary": (
            "Platform and mixed have independent held-out runs. Radio and network "
            "each have only one official run, so their source-class attribution "
            "cannot be independently estimated without leaking that run."
        ),
        "label_leakage_columns_removed": ["anomaly", "platform_label", "radio_label"],
        "local_checksum_manifest": str(manifest_path) if manifest_path.exists() else None,
        "run_quality_file": str(RUN_QUALITY_PATH),
        "ui_sample_file": str(UI_SAMPLE_PATH),
    }
    DATA_QUALITY_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data, selected, audit


if __name__ == "__main__":
    _, _, report = prepare_full_spotlight_dataset()
    print(json.dumps(report, ensure_ascii=False, indent=2))
