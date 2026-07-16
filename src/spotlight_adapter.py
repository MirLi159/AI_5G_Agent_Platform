import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_ROOT = Path(
    r"D:\Codex\work\5g_real_data_audit\extracted\spotlight_repo\sample"
)
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "spotlight_platform.csv"
UI_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "spotlight_ui_sample.csv"
AUDIT_PATH = PROJECT_ROOT / "reports" / "model_b1_data_quality.json"


def resolve_sample_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("AI5G_SPOTLIGHT_ROOT", DEFAULT_SAMPLE_ROOT))
    if not root.exists():
        raise FileNotFoundError(
            f"SpotLight sample root not found: {root}. Set AI5G_SPOTLIGHT_ROOT."
        )
    return root


def load_label_intervals(path: str | Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    intervals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        start, end = (int(value) for value in line.split(","))
        intervals.append(
            (pd.to_datetime(start, unit="ns"), pd.to_datetime(end, unit="ns"))
        )
    return sorted(set(intervals))


def clean_spotlight_platform(raw: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" not in raw.columns:
        raise ValueError("SpotLight platform CSV is missing timestamp")
    data = raw.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).reset_index(drop=True)
    drop_columns = [
        name for name in ["Unnamed: 0", "anomaly", "label", "group_id"]
        if name in data.columns
    ]
    feature_data = data.drop(columns=["timestamp", *drop_columns]).apply(
        pd.to_numeric, errors="coerce"
    )
    return pd.concat([data[["timestamp"]], feature_data], axis=1)


def attach_interval_labels(
    data: pd.DataFrame,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    result = data.copy()
    labels = np.zeros(len(result), dtype=np.int8)
    event_ids = np.full(len(result), -1, dtype=np.int16)
    for event_id, (start, end) in enumerate(intervals):
        mask = result["timestamp"].between(start, end).to_numpy()
        labels[mask] = 1
        event_ids[mask] = event_id

    origin = result["timestamp"].min()
    normal_groups = (
        (result["timestamp"] - origin).dt.total_seconds().floordiv(10).astype(int)
    )
    result["label"] = labels
    result["group_id"] = [
        f"anomaly_{event_id}" if event_id >= 0 else f"normal_{normal_group}"
        for event_id, normal_group in zip(event_ids, normal_groups)
    ]
    return result


def prepare_spotlight_dataset(
    root: str | Path | None = None,
    minimum_coverage: float = 0.90,
) -> tuple[pd.DataFrame, list[str], dict]:
    sample_root = resolve_sample_root(root)
    platform_path = sample_root / "platform.csv"
    label_path = sample_root / "label"
    if not platform_path.exists() or not label_path.exists():
        raise FileNotFoundError("SpotLight sample requires platform.csv and label")

    raw = pd.read_csv(platform_path, dtype=str, low_memory=False)
    clean = clean_spotlight_platform(raw)
    intervals = load_label_intervals(label_path)
    labeled = attach_interval_labels(clean, intervals)
    candidate_features = [
        name
        for name in clean.columns
        if name != "timestamp"
        and clean[name].notna().mean() >= minimum_coverage
        and clean[name].nunique(dropna=True) > 1
    ]
    if not candidate_features:
        raise ValueError("No usable SpotLight platform features remain after cleaning")

    output = labeled[["timestamp", *candidate_features, "label", "group_id"]]
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")
    output.drop(columns="group_id").to_csv(
        UI_SAMPLE_PATH, index=False, encoding="utf-8"
    )
    audit = {
        "dataset": "SpotLight official repository sample",
        "source_file": str(platform_path),
        "label_file": str(label_path),
        "source_rows": len(raw),
        "clean_rows": len(output),
        "invalid_timestamp_rows": len(raw) - len(clean),
        "feature_count": len(candidate_features),
        "minimum_feature_coverage": minimum_coverage,
        "missing_rate_selected_features": float(
            output[candidate_features].isna().mean().mean()
        ),
        "label_intervals": len(intervals),
        "positive_rows": int(output["label"].sum()),
        "negative_rows": int(output["label"].eq(0).sum()),
        "start": output["timestamp"].min().isoformat(),
        "end": output["timestamp"].max().isoformat(),
        "has_ground_truth_labels": True,
        "label_scope": "binary anomaly intervals for one official sample run",
        "limitation": (
            "The repository sample does not identify a multiclass fault name. "
            "It supports binary anomaly detection only."
        ),
    }
    AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output, candidate_features, audit
