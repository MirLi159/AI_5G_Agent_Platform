import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.live_pm_adapter import (
    KEY_COLUMNS,
    MODEL_FEATURES,
    NORMALIZED_COLUMNS,
    assign_time_split,
    iter_clean_live_pm,
    normalize_live_pm_frame,
    prepare_live_pm_dataset,
    resolve_source_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model_a_live_pm.joblib"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_a_summary.json"
SCORES_PATH = PROJECT_ROOT / "reports" / "model_a_scores.csv.gz"
TOP_ANOMALIES_PATH = PROJECT_ROOT / "reports" / "model_a_top_anomalies.csv"


def build_model_a() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=300,
                    max_samples=4096,
                    contamination="auto",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _reference_statistics(data: pd.DataFrame) -> dict:
    quantiles = data[MODEL_FEATURES].quantile(
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
    return {
        feature: {
            f"q{int(level * 100):02d}": float(quantiles.loc[level, feature])
            for level in quantiles.index
        }
        for feature in MODEL_FEATURES
    }


def load_model_a(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model A is not trained: {path}. Run scripts/train_real_models.py."
        )
    return joblib.load(path)


def _prepare_scoring_frame(data: pd.DataFrame) -> pd.DataFrame:
    if set(NORMALIZED_COLUMNS).issubset(data.columns):
        result = data.copy()
        result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
        result[MODEL_FEATURES] = result[MODEL_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )
        result = result.dropna(subset=KEY_COLUMNS)
        result = result.loc[~result[MODEL_FEATURES].isna().all(axis=1)]
        return result.reset_index(drop=True)
    result, _ = normalize_live_pm_frame(data)
    return result


def _candidate_faults(result: pd.DataFrame, reference: dict) -> pd.Series:
    labels = pd.Series("normal", index=result.index, dtype="string")
    anomaly = result["ml_is_anomaly"].eq(1)
    labels.loc[anomaly] = "unknown_anomaly"

    cqi_columns = [f"cqi_rank_{index}" for index in range(1, 5)]
    cqi_mean = result[cqi_columns].mean(axis=1)
    cqi_floor = float(
        np.mean([reference[column]["q05"] for column in cqi_columns])
    )
    radio_quality = anomaly & cqi_mean.le(cqi_floor)

    high_load = (
        anomaly
        & result["rb_utilization"].ge(reference["rb_utilization"]["q95"])
        & result["rrc_users"].ge(reference["rrc_users"]["q90"])
    )
    energy_total = (
        result["radio_unit_energy_consumption"]
        + result["baseband_energy_consumption"]
    )
    energy_high = (
        reference["radio_unit_energy_consumption"]["q99"]
        + reference["baseband_energy_consumption"]["q99"]
    )
    energy_anomaly = anomaly & energy_total.ge(energy_high)

    labels.loc[energy_anomaly] = "energy_anomaly_candidate"
    labels.loc[radio_quality] = "radio_quality_candidate"
    labels.loc[high_load] = "resource_congestion_candidate"
    return labels


def score_model_a_frame(
    data: pd.DataFrame,
    bundle: dict | None = None,
) -> pd.DataFrame:
    bundle = bundle or load_model_a()
    result = _prepare_scoring_frame(data)
    scores = -bundle["pipeline"].decision_function(result[MODEL_FEATURES])
    result["ml_anomaly_score"] = scores
    result["ml_is_anomaly"] = (scores >= bundle["threshold"]).astype("int8")
    result["predicted_fault_type"] = _candidate_faults(
        result, bundle["reference"]
    )
    return result


def _summary_from_scored(result: pd.DataFrame, source_scope: str) -> dict:
    anomalies = result["ml_is_anomaly"].eq(1)
    fault_counts = (
        result.loc[anomalies, "predicted_fault_type"].value_counts().to_dict()
    )
    rate = float(anomalies.mean()) if len(result) else 0.0
    top_columns = [
        *KEY_COLUMNS,
        "predicted_fault_type",
        "ml_anomaly_score",
    ]
    top = result.loc[anomalies].nlargest(10, "ml_anomaly_score")[top_columns]
    return {
        "model_key": "model_a",
        "model_name": "Isolation Forest",
        "dataset_kind": "live_pm",
        "dataset_name": "Dataset_03_NR_3500",
        "source_scope": source_scope,
        "rows": len(result),
        "ml_anomaly_count": int(anomalies.sum()),
        "ml_anomaly_rate": round(rate, 6),
        "fused_anomaly_count": int(anomalies.sum()),
        "fused_anomaly_rate": round(rate, 6),
        "fault_counts": {str(key): int(value) for key, value in fault_counts.items()},
        "fault_types": list(fault_counts),
        "top_anomalies": json.loads(
            top.to_json(orient="records", date_format="iso")
        ),
        "has_ground_truth_labels": False,
        "scientific_note": (
            "The commercial live-network data has no fault labels. Results are "
            "anomaly candidates, not confirmed faults; Accuracy/F1 are not reported."
        ),
    }


def score_model_a_file(
    path: str | Path,
    chunksize: int = 100_000,
    max_output_rows: int = 20_000,
) -> tuple[dict, pd.DataFrame]:
    source = Path(path)
    if source.stat().st_size < 40 * 1024 * 1024:
        result = score_model_a_frame(pd.read_csv(source, low_memory=False))
        return _summary_from_scored(result, "real-data development subset"), result

    bundle = load_model_a()
    top = pd.DataFrame()
    rows = 0
    anomaly_count = 0
    fault_counts: Counter = Counter()
    for data, _ in iter_clean_live_pm(source, chunksize):
        scored = score_model_a_frame(data, bundle)
        rows += len(scored)
        anomaly_count += int(scored["ml_is_anomaly"].sum())
        fault_counts.update(
            scored.loc[
                scored["ml_is_anomaly"].eq(1), "predicted_fault_type"
            ].tolist()
        )
        top = pd.concat([top, scored.nlargest(max_output_rows, "ml_anomaly_score")])
        top = top.nlargest(max_output_rows, "ml_anomaly_score")

    rate = anomaly_count / rows if rows else 0.0
    summary = {
        "model_key": "model_a",
        "model_name": "Isolation Forest",
        "dataset_kind": "live_pm",
        "dataset_name": "Dataset_03_NR_3500",
        "source_scope": "full commercial live-network dataset",
        "rows": rows,
        "ml_anomaly_count": anomaly_count,
        "ml_anomaly_rate": round(rate, 6),
        "fused_anomaly_count": anomaly_count,
        "fused_anomaly_rate": round(rate, 6),
        "fault_counts": {key: int(value) for key, value in fault_counts.items()},
        "fault_types": list(fault_counts),
        "top_anomalies": json.loads(
            top.head(10).to_json(orient="records", date_format="iso")
        ),
        "has_ground_truth_labels": False,
        "scientific_note": (
            "The commercial live-network data has no fault labels. Results are "
            "anomaly candidates, not confirmed faults; Accuracy/F1 are not reported."
        ),
    }
    return summary, top.reset_index(drop=True)


def _score_full_dataset(source: Path, audit: dict, bundle: dict) -> dict:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    split_stats = defaultdict(lambda: {"rows": 0, "anomalies": 0})
    fault_counts: Counter = Counter()
    cell_stats = defaultdict(lambda: [0, 0])
    top = pd.DataFrame()
    output_columns = [
        *KEY_COLUMNS,
        "split",
        "ml_anomaly_score",
        "ml_is_anomaly",
        "predicted_fault_type",
    ]

    with gzip.open(SCORES_PATH, "wt", encoding="utf-8", newline="") as output:
        first = True
        for data, _ in iter_clean_live_pm(source):
            data["split"] = assign_time_split(data, audit)
            scored = score_model_a_frame(data, bundle)
            scored[output_columns].to_csv(output, index=False, header=first)
            first = False

            for split, subset in scored.groupby("split"):
                split_stats[str(split)]["rows"] += len(subset)
                split_stats[str(split)]["anomalies"] += int(
                    subset["ml_is_anomaly"].sum()
                )
            anomaly_rows = scored.loc[scored["ml_is_anomaly"].eq(1)]
            fault_counts.update(anomaly_rows["predicted_fault_type"].tolist())
            for (station, sector), subset in scored.groupby(
                ["base_station", "sector"]
            ):
                key = f"{station}|{int(sector)}"
                cell_stats[key][0] += len(subset)
                cell_stats[key][1] += int(subset["ml_is_anomaly"].sum())
            top = pd.concat([top, scored.nlargest(200, "ml_anomaly_score")])
            top = top.nlargest(200, "ml_anomaly_score")

    top = top.sort_values("ml_anomaly_score", ascending=False).reset_index(drop=True)
    top.to_csv(TOP_ANOMALIES_PATH, index=False, encoding="utf-8")
    top_cells = sorted(
        (
            {
                "base_station_sector": key,
                "rows": values[0],
                "anomalies": values[1],
                "anomaly_rate": round(values[1] / values[0], 6),
            }
            for key, values in cell_stats.items()
        ),
        key=lambda item: (item["anomalies"], item["anomaly_rate"]),
        reverse=True,
    )[:10]
    return {
        "split_results": {
            split: {
                **values,
                "anomaly_rate": round(values["anomalies"] / values["rows"], 6),
            }
            for split, values in split_stats.items()
        },
        "detected_anomalies": int(sum(fault_counts.values())),
        "fault_candidate_counts": {
            key: int(value) for key, value in fault_counts.items()
        },
        "top_affected_cells": top_cells,
        "score_file": str(SCORES_PATH),
        "top_anomalies_file": str(TOP_ANOMALIES_PATH),
    }


def train_model_a(path: str | Path | None = None) -> dict:
    source = resolve_source_path(path)
    development, audit = prepare_live_pm_dataset(source)
    train = development.loc[development["split"] == "train"].copy()
    if len(train) < 1_000:
        raise ValueError("Model A requires at least 1,000 real training rows")

    pipeline = build_model_a()
    pipeline.fit(train[MODEL_FEATURES])
    train_scores = -pipeline.decision_function(train[MODEL_FEATURES])
    threshold = float(np.quantile(train_scores, 0.98))
    reference = _reference_statistics(train)
    bundle = {
        "model_key": "model_a",
        "pipeline": pipeline,
        "features": MODEL_FEATURES,
        "threshold": threshold,
        "threshold_policy": "98th percentile of chronological training scores",
        "reference": reference,
        "dataset": "Dataset_03_NR_3500",
        "source_file": str(source),
        "has_ground_truth_labels": False,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    full_results = _score_full_dataset(source, audit, bundle)
    summary = {
        "model_key": "model_a",
        "algorithm": "StandardScaler + IsolationForest",
        "model_file": str(MODEL_PATH),
        "features": MODEL_FEATURES,
        "training_rows": len(train),
        "threshold": threshold,
        "threshold_policy": bundle["threshold_policy"],
        "data_quality_report": audit,
        **full_results,
        "has_ground_truth_labels": False,
        "scientific_note": (
            "Dataset 03 is a real commercial network dataset without fault labels. "
            "No Accuracy, Precision, Recall or F1 is claimed for Model A."
        ),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(train_model_a(), ensure_ascii=False, indent=2))
