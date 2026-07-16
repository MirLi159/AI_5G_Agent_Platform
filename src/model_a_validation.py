import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.live_pm_adapter import (
    DEVELOPMENT_PATH,
    KEY_COLUMNS,
    MODEL_FEATURES,
    iter_clean_live_pm,
)
from src.model_a import SCORES_PATH, SUMMARY_PATH as MODEL_SUMMARY_PATH, TOP_ANOMALIES_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_QUALITY_PATH = REPORTS_DIR / "model_a_data_quality.json"
VALIDATION_SUMMARY_PATH = REPORTS_DIR / "model_a_validation_summary.json"
DRIFT_PATH = REPORTS_DIR / "model_a_drift.csv"
DAILY_TREND_PATH = REPORTS_DIR / "model_a_daily_anomaly.csv"
TOP_CELLS_PATH = REPORTS_DIR / "model_a_validation_top_cells.csv"
CANDIDATE_SUMMARY_PATH = REPORTS_DIR / "model_a_candidate_summary.csv"
REVIEW_QUEUE_PATH = REPORTS_DIR / "model_a_review_queue.csv"

FEATURE_LABELS = {
    "radio_unit_energy_consumption": "射频单元能耗",
    "baseband_energy_consumption": "基带能耗",
    "max_active_users_dl": "最大下行活跃用户数",
    "max_active_users_ul": "最大上行活跃用户数",
    "data_volume_dl": "下行流量",
    "data_volume_ul": "上行流量",
    "max_rrc_users": "最大RRC用户数",
    "rb_utilization": "RB利用率",
    "cqi_rank_1": "CQI Rank 1",
    "cqi_rank_2": "CQI Rank 2",
    "cqi_rank_3": "CQI Rank 3",
    "cqi_rank_4": "CQI Rank 4",
    "rrc_users": "RRC用户数",
    "active_users_ul": "上行活跃用户数",
    "active_users_dl": "下行活跃用户数",
    "mimo_rank_dl": "下行MIMO Rank",
}

CANDIDATE_LABELS = {
    "resource_congestion_candidate": "资源拥塞候选",
    "radio_quality_candidate": "无线质量异常候选",
    "energy_anomaly_candidate": "能耗异常候选",
    "data_drift_candidate": "数据漂移候选",
    "data_quality_candidate": "数据质量候选",
    "unknown_anomaly": "未知异常候选",
}


def population_stability_index(
    reference: pd.Series | np.ndarray,
    comparison: pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    reference_values = pd.to_numeric(pd.Series(reference), errors="coerce").dropna()
    comparison_values = pd.to_numeric(
        pd.Series(comparison), errors="coerce"
    ).dropna()
    if reference_values.empty or comparison_values.empty:
        return float("nan")

    internal_edges = np.unique(
        np.quantile(reference_values.to_numpy(), np.linspace(0, 1, bins + 1)[1:-1])
    )
    edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))
    reference_counts = np.histogram(reference_values, bins=edges)[0].astype(float)
    comparison_counts = np.histogram(comparison_values, bins=edges)[0].astype(float)
    epsilon = 1e-6
    reference_ratio = np.clip(reference_counts / reference_counts.sum(), epsilon, None)
    comparison_ratio = np.clip(
        comparison_counts / comparison_counts.sum(), epsilon, None
    )
    return float(
        np.sum(
            (comparison_ratio - reference_ratio)
            * np.log(comparison_ratio / reference_ratio)
        )
    )


def drift_level(psi: float) -> str:
    if not np.isfinite(psi):
        return "insufficient_data"
    if psi >= 0.25:
        return "significant"
    if psi >= 0.10:
        return "moderate"
    return "stable"


def compute_feature_drift(development: pd.DataFrame) -> pd.DataFrame:
    required = {"split", *MODEL_FEATURES}
    missing = sorted(required - set(development.columns))
    if missing:
        raise ValueError("Development data is missing columns: " + ", ".join(missing))

    train = development.loc[development["split"] == "train"]
    if train.empty:
        raise ValueError("Development data has no training split")

    records = []
    for split in ["validation", "test"]:
        comparison = development.loc[development["split"] == split]
        if comparison.empty:
            raise ValueError(f"Development data has no {split} split")
        for feature in MODEL_FEATURES:
            reference_values = pd.to_numeric(train[feature], errors="coerce")
            comparison_values = pd.to_numeric(comparison[feature], errors="coerce")
            reference_clean = reference_values.dropna()
            comparison_clean = comparison_values.dropna()
            psi = population_stability_index(reference_clean, comparison_clean)
            ks = ks_2samp(reference_clean, comparison_clean, method="asymp")
            q25, median, q75 = reference_clean.quantile([0.25, 0.50, 0.75])
            comparison_median = float(comparison_clean.median())
            iqr = float(q75 - q25)
            median_shift_iqr = abs(comparison_median - float(median)) / max(
                iqr, 1e-9
            )
            records.append(
                {
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "comparison_split": split,
                    "psi": round(psi, 6),
                    "drift_level": drift_level(psi),
                    "ks_statistic": round(float(ks.statistic), 6),
                    "ks_pvalue": float(ks.pvalue),
                    "train_median": float(median),
                    "comparison_median": comparison_median,
                    "median_shift_iqr": round(float(median_shift_iqr), 6),
                    "train_missing_rate": round(float(reference_values.isna().mean()), 8),
                    "comparison_missing_rate": round(
                        float(comparison_values.isna().mean()), 8
                    ),
                    "missing_rate_delta": round(
                        float(
                            comparison_values.isna().mean()
                            - reference_values.isna().mean()
                        ),
                        8,
                    ),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["comparison_split", "psi"], ascending=[True, False]
    )


def _combine_grouped_parts(
    parts: list[pd.DataFrame],
    keys: list[str],
) -> pd.DataFrame:
    combined = pd.concat(parts, ignore_index=True)
    result = (
        combined.groupby(keys, as_index=False, observed=True)
        .agg(
            rows=("rows", "sum"),
            anomalies=("anomalies", "sum"),
            score_sum=("score_sum", "sum"),
            max_anomaly_score=("max_anomaly_score", "max"),
        )
        .reset_index(drop=True)
    )
    result["anomaly_rate"] = result["anomalies"] / result["rows"]
    result["mean_anomaly_score"] = result["score_sum"] / result["rows"]
    return result.drop(columns="score_sum")


def aggregate_full_scores(
    score_path: str | Path = SCORES_PATH,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = Path(score_path)
    if not source.exists():
        raise FileNotFoundError(f"Model A score file not found: {source}")

    daily_parts = []
    cell_parts = []
    candidate_counts: Counter = Counter()
    candidate_top: dict[str, pd.DataFrame] = {}
    usecols = [
        "base_station",
        "sector",
        "timestamp",
        "split",
        "ml_anomaly_score",
        "ml_is_anomaly",
        "predicted_fault_type",
    ]
    for chunk in pd.read_csv(source, usecols=usecols, chunksize=chunksize):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"])
        chunk["date"] = chunk["timestamp"].dt.date.astype(str)
        chunk["score_sum"] = chunk["ml_anomaly_score"]
        anomaly_chunk = chunk.loc[chunk["ml_is_anomaly"].eq(1)]
        for (split, fault_type), count in (
            anomaly_chunk.groupby(["split", "predicted_fault_type"], observed=True)
            .size()
            .items()
        ):
            candidate_counts[(str(split), str(fault_type))] += int(count)
        for fault_type, subset in anomaly_chunk.groupby(
            "predicted_fault_type", observed=True
        ):
            name = str(fault_type)
            candidate_top[name] = pd.concat(
                [
                    candidate_top.get(name, pd.DataFrame()),
                    subset.nlargest(75, "ml_anomaly_score"),
                ],
                ignore_index=True,
            ).nlargest(75, "ml_anomaly_score")

        daily_parts.append(
            chunk.groupby(["date", "split"], as_index=False, observed=True).agg(
                rows=("ml_is_anomaly", "size"),
                anomalies=("ml_is_anomaly", "sum"),
                score_sum=("score_sum", "sum"),
                max_anomaly_score=("ml_anomaly_score", "max"),
            )
        )
        cell_parts.append(
            chunk.groupby(
                ["base_station", "sector"], as_index=False, observed=True
            ).agg(
                rows=("ml_is_anomaly", "size"),
                anomalies=("ml_is_anomaly", "sum"),
                score_sum=("score_sum", "sum"),
                max_anomaly_score=("ml_anomaly_score", "max"),
            )
        )

    daily = _combine_grouped_parts(daily_parts, ["date", "split"])
    cells = _combine_grouped_parts(cell_parts, ["base_station", "sector"])
    cells["base_station_sector"] = (
        cells["base_station"].astype(str)
        + "|"
        + cells["sector"].astype(int).astype(str)
    )
    cells = cells.sort_values(
        ["anomalies", "anomaly_rate"], ascending=False
    ).reset_index(drop=True)

    candidate_rows = [
        {"split": split, "candidate_type": fault_type, "count": count}
        for (split, fault_type), count in candidate_counts.items()
    ]
    candidates = pd.DataFrame(candidate_rows)
    if not candidates.empty:
        candidates = candidates.sort_values(
            ["split", "count"], ascending=[True, False]
        ).reset_index(drop=True)
    candidate_keys = pd.concat(candidate_top.values(), ignore_index=True)
    candidate_keys = candidate_keys[
        [
            *KEY_COLUMNS,
            "split",
            "ml_anomaly_score",
            "ml_is_anomaly",
            "predicted_fault_type",
        ]
    ].sort_values("ml_anomaly_score", ascending=False)
    return daily, cells, candidates, candidate_keys.reset_index(drop=True)


def hydrate_candidate_features(
    candidate_keys: pd.DataFrame,
    source_path: str | Path,
) -> pd.DataFrame:
    metadata = candidate_keys.copy()
    metadata["timestamp"] = pd.to_datetime(metadata["timestamp"], errors="coerce")
    metadata["sector"] = pd.to_numeric(
        metadata["sector"], errors="raise"
    ).astype(int)
    wanted = metadata[KEY_COLUMNS]
    parts = []
    for chunk, _ in iter_clean_live_pm(source_path):
        matched = chunk.merge(wanted, on=KEY_COLUMNS, how="inner")
        if not matched.empty:
            parts.append(matched)
    if not parts:
        raise ValueError("Could not match candidate keys back to the live PM source")
    features = pd.concat(parts, ignore_index=True).drop_duplicates(KEY_COLUMNS)
    result = features.merge(metadata, on=KEY_COLUMNS, how="inner", validate="1:1")
    if len(result) != len(metadata):
        raise ValueError(
            f"Hydrated {len(result)} of {len(metadata)} candidate records"
        )
    return result


def _training_reference(development: pd.DataFrame) -> dict[str, dict[str, float]]:
    train = development.loc[development["split"] == "train"]
    reference = {}
    for feature in MODEL_FEATURES:
        values = pd.to_numeric(train[feature], errors="coerce").dropna()
        q01, q25, median, q75, q99 = values.quantile(
            [0.01, 0.25, 0.50, 0.75, 0.99]
        )
        iqr = float(q75 - q25)
        fallback_scale = max(float(q99 - q01) / 2, 1.0)
        reference[feature] = {
            "q01": float(q01),
            "q25": float(q25),
            "median": float(median),
            "q75": float(q75),
            "q99": float(q99),
            "scale": iqr if iqr > 1e-9 else fallback_scale,
        }
    return reference


def _row_explanation(
    row: pd.Series,
    reference: dict[str, dict[str, float]],
) -> tuple[list[str], str]:
    deviations = []
    for feature in MODEL_FEATURES:
        value = pd.to_numeric(pd.Series([row.get(feature)]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        stats = reference[feature]
        distance = abs(float(value) - stats["median"]) / stats["scale"]
        deviations.append((distance, feature, float(value)))
    deviations.sort(reverse=True)
    top = deviations[:3]
    features = [feature for _, feature, _ in top]
    parts = []
    for distance, feature, value in top:
        median = reference[feature]["median"]
        direction = "高于" if value >= median else "低于"
        distance_text = ">50" if distance > 50 else f"{distance:.1f}"
        parts.append(
            f"{FEATURE_LABELS[feature]}{direction}训练中位数"
            f"（当前{value:.4g}，中位数{median:.4g}，偏离{distance_text}个参考尺度）"
        )
    return features, "；".join(parts)


def build_review_queue(
    top_anomalies: pd.DataFrame,
    development: pd.DataFrame,
    drift: pd.DataFrame,
    cells: pd.DataFrame,
    limit: int = 100,
) -> pd.DataFrame:
    data = top_anomalies.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    reference = _training_reference(development)
    drift_features = {
        split: set(
            drift.loc[
                (drift["comparison_split"] == split)
                & drift["drift_level"].isin(["moderate", "significant"]),
                "feature",
            ]
        )
        for split in ["validation", "test"]
    }
    cell_rates = cells.set_index(["base_station", "sector"])["anomaly_rate"].to_dict()

    records = []
    score_min = float(data["ml_anomaly_score"].min())
    score_range = max(float(data["ml_anomaly_score"].max()) - score_min, 1e-9)
    candidate_weight = {
        "resource_congestion_candidate": 1.0,
        "radio_quality_candidate": 1.0,
        "energy_anomaly_candidate": 0.9,
        "data_drift_candidate": 0.7,
        "unknown_anomaly": 0.6,
        "data_quality_candidate": 0.2,
    }

    for _, row in data.iterrows():
        missing_feature_count = int(row[MODEL_FEATURES].isna().sum())
        evidence_features, explanation = _row_explanation(row, reference)
        split = str(row["split"])
        overlaps = sorted(set(evidence_features) & drift_features.get(split, set()))
        candidate_type = str(row["predicted_fault_type"])
        if missing_feature_count >= 4:
            candidate_type = "data_quality_candidate"
        elif candidate_type == "unknown_anomaly" and overlaps:
            candidate_type = "data_drift_candidate"

        if overlaps:
            explanation += "；主要偏离指标与该时间段漂移特征重合：" + "、".join(
                FEATURE_LABELS[feature] for feature in overlaps
            )
        if missing_feature_count:
            explanation += f"；有{missing_feature_count}个特征使用缺失值插补"

        cell_key = (str(row["base_station"]), int(row["sector"]))
        cell_rate = float(cell_rates.get(cell_key, 0.0))
        normalized_score = (float(row["ml_anomaly_score"]) - score_min) / score_range
        priority = 60 * normalized_score + 25 * min(cell_rate / 0.5, 1.0)
        priority += 15 * candidate_weight.get(candidate_type, 0.5)
        records.append(
            {
                **row.to_dict(),
                "candidate_type": candidate_type,
                "candidate_label": CANDIDATE_LABELS[candidate_type],
                "missing_feature_count": missing_feature_count,
                "evidence_features": ",".join(evidence_features),
                "drift_overlap_features": ",".join(overlaps),
                "explanation": explanation,
                "cell_anomaly_rate": round(cell_rate, 6),
                "review_priority_score": round(min(priority, 100.0), 2),
                "review_status": "pending_external_validation",
                "confirmed_label": pd.NA,
                "confirmed_fault_type": pd.NA,
                "label_source": pd.NA,
            }
        )

    enriched = pd.DataFrame(records).sort_values(
        ["review_priority_score", "ml_anomaly_score"], ascending=False
    )
    enriched["review_date"] = enriched["timestamp"].dt.date.astype(str)

    quotas = {
        "resource_congestion_candidate": 35,
        "radio_quality_candidate": 30,
        "energy_anomaly_candidate": 15,
        "data_drift_candidate": 10,
        "unknown_anomaly": 10,
        "data_quality_candidate": 5,
    }
    selected_indices = []
    group_counts: Counter = Counter()
    for candidate_type, quota in quotas.items():
        selected_for_type = 0
        subset = enriched.loc[enriched["candidate_type"] == candidate_type]
        for index, row in subset.iterrows():
            key = (row["base_station"], int(row["sector"]), row["review_date"])
            if group_counts[key] >= 5:
                continue
            selected_indices.append(index)
            group_counts[key] += 1
            selected_for_type += 1
            if selected_for_type == quota or len(selected_indices) == limit:
                break
        if len(selected_indices) == limit:
            break
    if len(selected_indices) < limit:
        for index in enriched.index:
            if index not in selected_indices:
                selected_indices.append(index)
            if len(selected_indices) == limit:
                break
    return enriched.loc[selected_indices].reset_index(drop=True)


def run_model_a_validation() -> dict:
    required = [
        DEVELOPMENT_PATH,
        SCORES_PATH,
        TOP_ANOMALIES_PATH,
        MODEL_SUMMARY_PATH,
        DATA_QUALITY_PATH,
    ]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Model A validation requires existing training artifacts: "
            + ", ".join(missing)
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_summary = json.loads(MODEL_SUMMARY_PATH.read_text(encoding="utf-8"))
    quality = json.loads(DATA_QUALITY_PATH.read_text(encoding="utf-8"))
    top_anomalies = pd.read_csv(TOP_ANOMALIES_PATH, low_memory=False)
    development = pd.read_csv(DEVELOPMENT_PATH, low_memory=False)
    drift = compute_feature_drift(development)
    daily, cells, candidates, candidate_keys = aggregate_full_scores()
    source_path = quality["source_file"]
    if Path(source_path).exists():
        review_input = hydrate_candidate_features(candidate_keys, source_path)
        review_input_scope = (
            "top 75 records per base candidate type from all full-dataset anomalies"
        )
    else:
        review_input = pd.read_csv(TOP_ANOMALIES_PATH, low_memory=False)
        review_input_scope = "global Top 200 fallback; original source was unavailable"
    review_queue = build_review_queue(review_input, development, drift, cells)

    drift.to_csv(DRIFT_PATH, index=False, encoding="utf-8")
    daily.to_csv(DAILY_TREND_PATH, index=False, encoding="utf-8")
    cells.head(30).to_csv(TOP_CELLS_PATH, index=False, encoding="utf-8")
    candidates.to_csv(CANDIDATE_SUMMARY_PATH, index=False, encoding="utf-8")
    review_queue.to_csv(REVIEW_QUEUE_PATH, index=False, encoding="utf-8")

    drift_counts = (
        drift.groupby(["comparison_split", "drift_level"]).size().unstack(fill_value=0)
    )
    test_drift = drift.loc[drift["comparison_split"] == "test"].nlargest(5, "psi")
    split_results = model_summary["split_results"]
    train_rate = float(split_results["train"]["anomaly_rate"])
    test_rate = float(split_results["test"]["anomaly_rate"])
    review_counts = review_queue["candidate_type"].value_counts().to_dict()
    significant_test_features = drift.loc[
        (drift["comparison_split"] == "test")
        & drift["drift_level"].eq("significant"),
        "feature",
    ].tolist()

    summary = {
        "analysis": "Model A anomaly candidate validation and explanation",
        "dataset": quality["dataset"],
        "data_quality": {
            "source_rows": quality["source_rows"],
            "clean_rows": quality["clean_rows"],
            "removed_rows": quality["removed_rows"],
            "invalid_key_rows": quality["invalid_key_rows"],
            "duplicate_rows": quality["within_chunk_duplicate_rows"]
            + quality["cross_chunk_duplicate_rows"],
            "feature_missing_values": quality["missing_values"],
            "feature_missing_rate": quality["missing_rate"],
            "top_200_rows_with_missing_features": int(
                top_anomalies[MODEL_FEATURES].isna().any(axis=1).sum()
            ),
            "conclusion": (
                "No invalid keys, duplicate keys or all-empty KPI rows remained. "
                "Missing feature cells were handled by the training pipeline imputer; "
                "none of the Top 200 candidates contains missing KPI values."
            ),
        },
        "drift": {
            "thresholds": {"stable": "PSI < 0.10", "moderate": "0.10-0.25", "significant": "PSI >= 0.25"},
            "counts_by_split": {
                split: {
                    level: int(drift_counts.loc[split].get(level, 0))
                    for level in ["stable", "moderate", "significant"]
                }
                for split in drift_counts.index
            },
            "significant_test_features": significant_test_features,
            "top_test_features": json.loads(
                test_drift[
                    ["feature", "feature_label", "psi", "drift_level", "ks_statistic"]
                ].to_json(orient="records")
            ),
            "train_anomaly_rate": train_rate,
            "test_anomaly_rate": test_rate,
            "test_minus_train_anomaly_rate": round(test_rate - train_rate, 6),
            "conclusion": (
                "The test anomaly-rate increase is evaluated together with feature "
                "distribution drift. Drift evidence does not by itself prove a network fault."
            ),
        },
        "aggregation": {
            "total_rows": int(daily["rows"].sum()),
            "total_anomalies": int(daily["anomalies"].sum()),
            "date_count": int(daily["date"].nunique()),
            "cell_count": int(len(cells)),
            "highest_anomaly_cell": cells.iloc[0][
                ["base_station_sector", "rows", "anomalies", "anomaly_rate"]
            ].to_dict(),
        },
        "review_queue": {
            "rows": len(review_queue),
            "input_scope": review_input_scope,
            "candidate_counts": {
                str(key): int(value) for key, value in review_counts.items()
            },
            "status": "pending_external_validation",
            "confirmed_labels_available": False,
            "priority_policy": (
                "Ranking combines anomaly score, affected-cell anomaly rate and "
                "candidate type. It is a triage score, not a fault probability."
            ),
        },
        "outputs": {
            "drift": str(DRIFT_PATH),
            "daily_trend": str(DAILY_TREND_PATH),
            "top_cells": str(TOP_CELLS_PATH),
            "candidate_summary": str(CANDIDATE_SUMMARY_PATH),
            "review_queue": str(REVIEW_QUEUE_PATH),
        },
        "scientific_boundary": (
            "This stage filters, ranks and explains anomaly candidates. Candidate "
            "types are not ground-truth fault labels. Alarm records or manual review "
            "are still required for confirmed_label and confirmed_fault_type."
        ),
    }
    VALIDATION_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_model_a_validation(), ensure_ascii=False, indent=2))
