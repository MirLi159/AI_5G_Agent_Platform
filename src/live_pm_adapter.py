import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_PATH = Path(
    r"D:\Codex\work\5g_real_data_audit\extracted\live_pm_03"
    r"\Dataset_03\Baseband_03\Dataset_03_NR_3500.csv"
)
DEVELOPMENT_PATH = PROJECT_ROOT / "data" / "processed" / "live_pm_development.csv"
UI_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "live_pm_ui_sample.csv"
AUDIT_PATH = PROJECT_ROOT / "reports" / "model_a_data_quality.json"

RAW_COLUMN_MAP = {
    "Base station": "base_station",
    "Sector": "sector",
    "Timestamp": "timestamp",
    "Radio unit energy consumption": "radio_unit_energy_consumption",
    "Baseband energy consumption": "baseband_energy_consumption",
    "5G max active users DL": "max_active_users_dl",
    "5G max active users UL": "max_active_users_ul",
    "5G data volume DL": "data_volume_dl",
    "5G data volume UL": "data_volume_ul",
    "5G max RRC users": "max_rrc_users",
    "5G RB utilization": "rb_utilization",
    "5G CQI rank 1": "cqi_rank_1",
    "5G CQI rank 2": "cqi_rank_2",
    "5G CQI rank 3": "cqi_rank_3",
    "5G CQI rank 4": "cqi_rank_4",
    "5G RRC users": "rrc_users",
    "5G active users UL": "active_users_ul",
    "5G active users DL": "active_users_dl",
    "5G MIMO rank DL": "mimo_rank_dl",
}

KEY_COLUMNS = ["base_station", "sector", "timestamp"]
MODEL_FEATURES = [
    "radio_unit_energy_consumption",
    "baseband_energy_consumption",
    "max_active_users_dl",
    "max_active_users_ul",
    "data_volume_dl",
    "data_volume_ul",
    "max_rrc_users",
    "rb_utilization",
    "cqi_rank_1",
    "cqi_rank_2",
    "cqi_rank_3",
    "cqi_rank_4",
    "rrc_users",
    "active_users_ul",
    "active_users_dl",
    "mimo_rank_dl",
]
NORMALIZED_COLUMNS = [*KEY_COLUMNS, *MODEL_FEATURES]


def resolve_source_path(path: str | Path | None = None) -> Path:
    source = Path(path or os.environ.get("AI5G_LIVE_PM_PATH", DEFAULT_SOURCE_PATH))
    if not source.exists():
        raise FileNotFoundError(
            f"Live PM source not found: {source}. Set AI5G_LIVE_PM_PATH."
        )
    return source


def normalize_live_pm_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if set(RAW_COLUMN_MAP).issubset(raw.columns):
        data = raw.rename(columns=RAW_COLUMN_MAP)[NORMALIZED_COLUMNS].copy()
    elif set(NORMALIZED_COLUMNS).issubset(raw.columns):
        data = raw[NORMALIZED_COLUMNS].copy()
    else:
        missing = sorted(set(RAW_COLUMN_MAP) - set(raw.columns))
        raise ValueError(
            "CSV is not a Dataset 03 NR 3500 file; missing columns: "
            + ", ".join(missing[:5])
        )

    source_rows = len(data)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["base_station"] = data["base_station"].astype("string").str.strip()
    data["sector"] = pd.to_numeric(data["sector"], errors="coerce")
    data[MODEL_FEATURES] = data[MODEL_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    invalid_key = (
        data["timestamp"].isna()
        | data["base_station"].isna()
        | data["base_station"].eq("")
        | data["sector"].isna()
    )
    empty_kpi = data[MODEL_FEATURES].isna().all(axis=1)
    data = data.loc[~invalid_key & ~empty_kpi].copy()
    duplicate_rows = int(data.duplicated(KEY_COLUMNS).sum())
    data = data.drop_duplicates(KEY_COLUMNS, keep="first")
    data["sector"] = data["sector"].astype("int16")

    return data, {
        "source_rows": source_rows,
        "invalid_key_rows": int(invalid_key.sum()),
        "empty_kpi_rows": int((empty_kpi & ~invalid_key).sum()),
        "within_chunk_duplicate_rows": duplicate_rows,
    }


def iter_clean_live_pm(
    path: str | Path | None = None,
    chunksize: int = 100_000,
) -> Iterator[tuple[pd.DataFrame, dict]]:
    source = resolve_source_path(path)
    seen_hashes: set[int] = set()
    for raw in pd.read_csv(source, chunksize=chunksize, low_memory=False):
        data, stats = normalize_live_pm_frame(raw)
        hashes = pd.util.hash_pandas_object(
            data[KEY_COLUMNS], index=False
        ).to_numpy(dtype=np.uint64)
        cross_duplicate = np.fromiter(
            (int(value) in seen_hashes for value in hashes),
            dtype=bool,
            count=len(hashes),
        )
        seen_hashes.update(int(value) for value in hashes[~cross_duplicate])
        stats["cross_chunk_duplicate_rows"] = int(cross_duplicate.sum())
        yield data.loc[~cross_duplicate].reset_index(drop=True), stats


def scan_live_pm(
    path: str | Path | None = None,
    chunksize: int = 100_000,
) -> dict:
    source = resolve_source_path(path)
    counters = {
        "source_rows": 0,
        "invalid_key_rows": 0,
        "empty_kpi_rows": 0,
        "within_chunk_duplicate_rows": 0,
        "cross_chunk_duplicate_rows": 0,
    }
    clean_rows = 0
    missing = pd.Series(0, index=MODEL_FEATURES, dtype="int64")
    start = None
    end = None
    stations: set[str] = set()
    cells: set[tuple[str, int]] = set()

    for data, stats in iter_clean_live_pm(source, chunksize):
        for key in counters:
            counters[key] += stats[key]
        clean_rows += len(data)
        missing = missing.add(data[MODEL_FEATURES].isna().sum(), fill_value=0)
        chunk_start = data["timestamp"].min()
        chunk_end = data["timestamp"].max()
        start = chunk_start if start is None else min(start, chunk_start)
        end = chunk_end if end is None else max(end, chunk_end)
        stations.update(data["base_station"].dropna().astype(str))
        cells.update(
            zip(data["base_station"].astype(str), data["sector"].astype(int))
        )

    if not clean_rows or start is None or end is None:
        raise ValueError("No valid rows remain after cleaning the live PM dataset")

    duration = end - start
    train_end = start + duration * 0.70
    validation_end = start + duration * 0.85
    return {
        "dataset": "Dataset_03_NR_3500",
        "source_file": str(source),
        "source_rows": counters["source_rows"],
        "clean_rows": clean_rows,
        "removed_rows": counters["source_rows"] - clean_rows,
        **{key: value for key, value in counters.items() if key != "source_rows"},
        "missing_values": int(missing.sum()),
        "missing_rate": float(missing.sum() / (clean_rows * len(MODEL_FEATURES))),
        "feature_missing_rate": {
            key: round(float(value / clean_rows), 8)
            for key, value in missing.items()
        },
        "base_station_count": len(stations),
        "cell_count": len(cells),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "train_end": train_end.isoformat(),
        "validation_end": validation_end.isoformat(),
        "split_policy": "elapsed-time 70/15/15; no random row split",
        "has_ground_truth_labels": False,
    }


def assign_time_split(data: pd.DataFrame, audit: dict) -> pd.Series:
    train_end = pd.Timestamp(audit["train_end"])
    validation_end = pd.Timestamp(audit["validation_end"])
    return pd.Series(
        np.select(
            [data["timestamp"] <= train_end, data["timestamp"] <= validation_end],
            ["train", "validation"],
            default="test",
        ),
        index=data.index,
        dtype="string",
    )


def prepare_live_pm_dataset(
    path: str | Path | None = None,
    chunksize: int = 100_000,
    sample_fraction: float = 0.08,
) -> tuple[pd.DataFrame, dict]:
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")

    source = resolve_source_path(path)
    audit = scan_live_pm(source, chunksize)
    split_counts = {"train": 0, "validation": 0, "test": 0}
    sample_parts = []
    cutoff = int(round(sample_fraction * 10_000))

    for data, _ in iter_clean_live_pm(source, chunksize):
        data["split"] = assign_time_split(data, audit)
        for split, count in data["split"].value_counts().items():
            split_counts[str(split)] += int(count)
        hashes = pd.util.hash_pandas_object(
            data[KEY_COLUMNS], index=False
        ).to_numpy(dtype=np.uint64)
        selected = hashes % 10_000 < cutoff
        if selected.any():
            sample_parts.append(data.loc[selected])

    development = pd.concat(sample_parts, ignore_index=True)
    limits = {"train": 100_000, "validation": 30_000, "test": 30_000}
    limited_parts = []
    for split, limit in limits.items():
        subset = development.loc[development["split"] == split]
        if len(subset) > limit:
            subset = subset.sample(n=limit, random_state=42)
        limited_parts.append(subset)
    development = (
        pd.concat(limited_parts, ignore_index=True)
        .sort_values(["timestamp", "base_station", "sector"])
        .reset_index(drop=True)
    )

    ui_parts = []
    for split in ["train", "validation", "test"]:
        subset = development.loc[development["split"] == split]
        ui_parts.append(
            subset.sample(n=min(5_000, len(subset)), random_state=84)
        )
    ui_sample = (
        pd.concat(ui_parts, ignore_index=True)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    DEVELOPMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    development.to_csv(DEVELOPMENT_PATH, index=False, encoding="utf-8")
    ui_sample.to_csv(UI_SAMPLE_PATH, index=False, encoding="utf-8")
    audit.update(
        {
            "split_rows": split_counts,
            "development_sample_rows": len(development),
            "development_sample_by_split": {
                str(key): int(value)
                for key, value in development["split"].value_counts().items()
            },
            "ui_sample_rows": len(ui_sample),
            "sampling_method": (
                f"deterministic key hash sample ({sample_fraction:.1%}), "
                "then capped by split"
            ),
        }
    )
    AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return development, audit
