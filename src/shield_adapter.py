import json
import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_PATH = Path(
    r"D:\Codex\work\5g_real_data_audit\extracted\shield"
    r"\SHIELD_Dataset_v1\data\processed\fused_data.csv"
)
DEFAULT_OFFICIAL_MODEL_ROOT = Path(
    r"D:\Codex\work\MLSysOps_Android_JD\models\pretrained\r0"
)
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "shield_fused_data.csv"
UI_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "shield_ui_sample.csv"
AUDIT_PATH = PROJECT_ROOT / "reports" / "model_b2_data_quality.json"

BASE_METRICS = [
    "ssRsrp",
    "ssRsrq",
    "ssSinr",
    "ecsq_idx0",
    "ecsq_idx1",
    "ecsq_idx2",
    "ecsq_idx5",
    "ecsq_idx6",
    "ecsq_idx8",
    "thermal_idx3",
    "thermal_idx5",
    "erftx_idx9",
]
AGGREGATIONS = ["mean", "max", "min", "std", "amplitude"]
FEATURE_COLUMNS = [
    f"{metric}_{aggregation}"
    for metric in BASE_METRICS
    for aggregation in AGGREGATIONS
]


def resolve_source_path(path: str | Path | None = None) -> Path:
    source = Path(path or os.environ.get("AI5G_SHIELD_PATH", DEFAULT_SOURCE_PATH))
    if not source.exists():
        raise FileNotFoundError(
            f"SHIELD fused data not found: {source}. Set AI5G_SHIELD_PATH."
        )
    return source


def resolve_official_model_root(path: str | Path | None = None) -> Path:
    root = Path(
        path
        or os.environ.get("AI5G_SHIELD_MODEL_ROOT", DEFAULT_OFFICIAL_MODEL_ROOT)
    )
    required = [root / "lstm_model.pth", root / "lstm_scaler.pkl"]
    missing = [str(item) for item in required if not item.exists()]
    if missing:
        raise FileNotFoundError(
            "SHIELD official r0 artifacts are missing: " + ", ".join(missing)
        )
    return root


def clean_shield_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    timestamp_column = "timestep" if "timestep" in raw.columns else "timestamp"
    missing = sorted(set(FEATURE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(
            "CSV is not the SHIELD fused dataset; missing features: "
            + ", ".join(missing[:5])
        )
    if timestamp_column not in raw.columns:
        raise ValueError("SHIELD CSV is missing timestep/timestamp")

    source_rows = len(raw)
    data = raw[[timestamp_column, *FEATURE_COLUMNS]].copy()
    data = data.rename(columns={timestamp_column: "timestamp"})
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    invalid_timestamp_rows = int(data["timestamp"].isna().sum())
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp")
    duplicate_rows = int(data.duplicated("timestamp").sum())
    data = data.drop_duplicates("timestamp", keep="first").reset_index(drop=True)

    missing_before = int(data[FEATURE_COLUMNS].isna().sum().sum())
    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].interpolate(
        method="linear", limit_direction="both"
    )
    remaining_missing = int(data[FEATURE_COLUMNS].isna().sum().sum())
    if remaining_missing:
        raise ValueError(
            f"SHIELD cleaning left {remaining_missing} missing feature values"
        )

    intervals = data["timestamp"].diff().dt.total_seconds().dropna()
    return data, {
        "source_rows": source_rows,
        "clean_rows": len(data),
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "duplicate_timestamp_rows": duplicate_rows,
        "missing_values_before_interpolation": missing_before,
        "missing_values_after_interpolation": remaining_missing,
        "median_sampling_interval_seconds": (
            float(intervals.median()) if not intervals.empty else None
        ),
        "maximum_sampling_interval_seconds": (
            float(intervals.max()) if not intervals.empty else None
        ),
        "sampling_gaps_over_2_seconds": int(intervals.gt(2.0).sum()),
    }


def prepare_shield_dataset(
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    source = resolve_source_path(path)
    raw = pd.read_csv(source, low_memory=False)
    data, stats = clean_shield_frame(raw)
    if len(data) < 10:
        raise ValueError("SHIELD data requires at least 10 chronological rows")

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")
    data.to_csv(UI_SAMPLE_PATH, index=False, encoding="utf-8")

    audit = {
        "dataset": "SHIELD Dataset v1",
        "source_file": str(source),
        **stats,
        "feature_count": len(FEATURE_COLUMNS),
        "start": data["timestamp"].min().isoformat(),
        "end": data["timestamp"].max().isoformat(),
        "sampling_frequency": "approximately 1 Hz",
        "window_size": 10,
        "has_ground_truth_labels": False,
        "task": "binary 5G jamming inference with the official pretrained r0 LSTM",
        "device_scope": "OnePlus Nord 2T 5G physical testbed traces",
        "limitation": (
            "The released fused CSV has no row-level labels. It can demonstrate "
            "official-model inference, but cannot independently produce Accuracy/F1."
        ),
    }
    AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data, audit
