import gc
import gzip
import json
import threading
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import psutil
import torch

from src.database import list_model_a_reviews
from src.live_pm_adapter import (
    AUDIT_PATH,
    DEVELOPMENT_PATH,
    KEY_COLUMNS,
    MODEL_FEATURES,
    assign_time_split,
    iter_clean_live_pm,
    prepare_live_pm_dataset,
    resolve_source_path,
)
from src.model_a import MODEL_PATH, build_model_a, load_model_a
from src.model_a_baselines import (
    AUTOENCODER_MODEL_PATH,
    ROBUST_MODEL_PATH,
    autoencoder_scores,
    create_autoencoder_runtime,
    fit_robust_zscore,
    load_autoencoder,
    load_robust_zscore,
    robust_zscore_scores,
    train_autoencoder,
)
from src.model_a_review import MIN_REVIEWS_PER_STRATUM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SUMMARY_PATH = REPORTS_DIR / "model_a_benchmark_summary.json"
MODEL_METRICS_PATH = REPORTS_DIR / "model_a_benchmark_metrics.csv"
OVERLAP_PATH = REPORTS_DIR / "model_a_benchmark_overlap.csv"
DAILY_PATH = REPORTS_DIR / "model_a_benchmark_daily.csv"
TRAINING_HISTORY_PATH = REPORTS_DIR / "model_a_autoencoder_training.csv"
SCORES_PATH = REPORTS_DIR / "model_a_benchmark_scores.csv.gz"
REPORT_PATH = REPORTS_DIR / "model_a_benchmark.md"
TOP_K = 1000

MODEL_LABELS = {
    "isolation_forest": "Isolation Forest",
    "robust_zscore": "Robust Z-score",
    "autoencoder": "Autoencoder",
}
MODEL_ALGORITHMS = {
    "isolation_forest": "StandardScaler + IsolationForest",
    "robust_zscore": "Median/MAD + maximum absolute robust Z-score",
    "autoencoder": "Robust scaling + 16-12-6-3-6-12-16 autoencoder",
}


class PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.02):
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.start_bytes = 0
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PeakRSSMonitor":
        self.start_bytes = self.process.memory_info().rss
        self.peak_bytes = self.start_bytes

        def sample() -> None:
            while not self._stop.wait(self.interval_seconds):
                self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)

    @property
    def delta_mb(self) -> float:
        return max(self.peak_bytes - self.start_bytes, 0) / 1024**2


def _load_development(source: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if DEVELOPMENT_PATH.exists() and AUDIT_PATH.exists():
        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        audited_source = Path(audit.get("source_file", ""))
        if audited_source.exists() and audited_source.resolve() == source.resolve():
            development = pd.read_csv(DEVELOPMENT_PATH, low_memory=False)
            development["timestamp"] = pd.to_datetime(
                development["timestamp"], errors="coerce"
            )
            return development, audit
    return prepare_live_pm_dataset(source)


def _model_file_size_mb(path: Path) -> float:
    return path.stat().st_size / 1024**2 if path.exists() else 0.0


def _fit_timed_isolation_forest(train: pd.DataFrame) -> dict[str, float]:
    started = time.perf_counter()
    pipeline = build_model_a()
    pipeline.fit(train[MODEL_FEATURES])
    scores = -pipeline.decision_function(train[MODEL_FEATURES])
    threshold = float(np.quantile(scores, 0.98))
    elapsed = time.perf_counter() - started
    del pipeline, scores
    gc.collect()
    return {"training_seconds": elapsed, "threshold": threshold}


def _combine_daily(parts: list[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(parts, ignore_index=True)
    return (
        combined.groupby(["date", "split"], as_index=False, observed=True)
        .sum(numeric_only=True)
        .sort_values(["date", "split"])
        .reset_index(drop=True)
    )


def _long_daily(daily: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for model_key in MODEL_LABELS:
        frame = daily[["date", "split", "rows", f"{model_key}_anomalies"]].copy()
        frame = frame.rename(columns={f"{model_key}_anomalies": "anomalies"})
        frame["model_key"] = model_key
        frame["model_name"] = MODEL_LABELS[model_key]
        frame["anomaly_rate"] = frame["anomalies"] / frame["rows"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["date", "model_key", "split"]
    )


def _score_full_dataset(
    source: Path,
    audit: dict[str, Any],
    robust_bundle: dict[str, Any],
    autoencoder_bundle: dict[str, Any],
    training_stats: dict[str, dict[str, Any]],
    chunksize: int = 100_000,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    isolation_bundle = load_model_a()
    autoencoder_runtime = create_autoencoder_runtime(autoencoder_bundle)
    if autoencoder_runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(autoencoder_runtime.device)

    score_seconds = {key: 0.0 for key in MODEL_LABELS}
    split_stats: dict[str, dict[str, dict[str, int]]] = {
        key: defaultdict(lambda: {"rows": 0, "anomalies": 0})
        for key in MODEL_LABELS
    }
    pair_keys = list(combinations(MODEL_LABELS, 2))
    pair_counts = {
        pair: {"intersection": 0, "union": 0, "agreement": 0}
        for pair in pair_keys
    }
    top_frames = {key: pd.DataFrame() for key in MODEL_LABELS}
    daily_parts: list[pd.DataFrame] = []
    total_rows = 0
    triple_intersection = 0
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)

    with PeakRSSMonitor() as scoring_memory, gzip.open(
        SCORES_PATH, "wt", encoding="utf-8", newline="", compresslevel=1
    ) as output:
        first = True
        for data, _ in iter_clean_live_pm(source, chunksize):
            data["split"] = assign_time_split(data, audit)
            features = data[MODEL_FEATURES]

            started = time.perf_counter()
            isolation_scores = -isolation_bundle["pipeline"].decision_function(features)
            score_seconds["isolation_forest"] += time.perf_counter() - started

            started = time.perf_counter()
            robust_scores = robust_zscore_scores(data, robust_bundle)
            score_seconds["robust_zscore"] += time.perf_counter() - started

            started = time.perf_counter()
            reconstruction_scores = autoencoder_scores(data, autoencoder_runtime)
            score_seconds["autoencoder"] += time.perf_counter() - started

            predictions = {
                "isolation_forest": (
                    isolation_scores >= isolation_bundle["threshold"]
                ).astype(np.int8),
                "robust_zscore": (
                    robust_scores >= robust_bundle["threshold"]
                ).astype(np.int8),
                "autoencoder": (
                    reconstruction_scores >= autoencoder_bundle["threshold"]
                ).astype(np.int8),
            }
            scores = {
                "isolation_forest": isolation_scores,
                "robust_zscore": robust_scores,
                "autoencoder": reconstruction_scores,
            }
            total_rows += len(data)

            score_output = data[[*KEY_COLUMNS, "split"]].copy()
            for model_key in MODEL_LABELS:
                score_output[f"{model_key}_score"] = scores[model_key]
                score_output[f"{model_key}_is_anomaly"] = predictions[model_key]
            score_output.to_csv(
                output,
                index=False,
                header=first,
                float_format="%.8g",
            )
            first = False

            for split, indexes in data.groupby("split", observed=True).groups.items():
                for model_key in MODEL_LABELS:
                    split_stats[model_key][str(split)]["rows"] += len(indexes)
                    split_stats[model_key][str(split)]["anomalies"] += int(
                        predictions[model_key][indexes].sum()
                    )

            daily_source = pd.DataFrame(
                {
                    "date": data["timestamp"].dt.date.astype(str),
                    "split": data["split"].astype(str),
                    **{
                        f"{key}_anomalies": values
                        for key, values in predictions.items()
                    },
                }
            )
            daily_parts.append(
                daily_source.groupby(
                    ["date", "split"], as_index=False, observed=True
                ).agg(
                    rows=("isolation_forest_anomalies", "size"),
                    **{
                        f"{key}_anomalies": (f"{key}_anomalies", "sum")
                        for key in MODEL_LABELS
                    },
                )
            )

            candidate_hashes = pd.util.hash_pandas_object(
                data[KEY_COLUMNS], index=False
            ).to_numpy(dtype=np.uint64)
            for model_key in MODEL_LABELS:
                candidates = pd.DataFrame(
                    {"candidate_hash": candidate_hashes, "score": scores[model_key]}
                )
                top_frames[model_key] = pd.concat(
                    [top_frames[model_key], candidates.nlargest(TOP_K, "score")],
                    ignore_index=True,
                ).nlargest(TOP_K, "score")

            for first_model, second_model in pair_keys:
                first_prediction = predictions[first_model].astype(bool)
                second_prediction = predictions[second_model].astype(bool)
                counts = pair_counts[(first_model, second_model)]
                counts["intersection"] += int(
                    np.logical_and(first_prediction, second_prediction).sum()
                )
                counts["union"] += int(
                    np.logical_or(first_prediction, second_prediction).sum()
                )
                counts["agreement"] += int(
                    (first_prediction == second_prediction).sum()
                )
            triple_intersection += int(
                np.logical_and.reduce(
                    [values.astype(bool) for values in predictions.values()]
                ).sum()
            )

    daily_wide = _combine_daily(daily_parts)
    daily = _long_daily(daily_wide)
    daily.to_csv(DAILY_PATH, index=False, encoding="utf-8")

    overlap_rows = []
    for first_model, second_model in pair_keys:
        counts = pair_counts[(first_model, second_model)]
        overlap_rows.append(
            {
                "scope": "all_flagged_candidates",
                "model_a": first_model,
                "model_b": second_model,
                "intersection": counts["intersection"],
                "union": counts["union"],
                "jaccard": (
                    counts["intersection"] / counts["union"]
                    if counts["union"]
                    else 0.0
                ),
                "agreement_rate": counts["agreement"] / total_rows,
                "top_k": pd.NA,
            }
        )
        first_top = set(top_frames[first_model]["candidate_hash"].astype(str))
        second_top = set(top_frames[second_model]["candidate_hash"].astype(str))
        top_union = first_top | second_top
        overlap_rows.append(
            {
                "scope": "top_score_candidates",
                "model_a": first_model,
                "model_b": second_model,
                "intersection": len(first_top & second_top),
                "union": len(top_union),
                "jaccard": len(first_top & second_top) / len(top_union),
                "agreement_rate": pd.NA,
                "top_k": TOP_K,
            }
        )
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(OVERLAP_PATH, index=False, encoding="utf-8")

    model_paths = {
        "isolation_forest": MODEL_PATH,
        "robust_zscore": ROBUST_MODEL_PATH,
        "autoencoder": AUTOENCODER_MODEL_PATH,
    }
    thresholds = {
        "isolation_forest": float(isolation_bundle["threshold"]),
        "robust_zscore": float(robust_bundle["threshold"]),
        "autoencoder": float(autoencoder_bundle["threshold"]),
    }
    threshold_policies = {
        "isolation_forest": isolation_bundle["threshold_policy"],
        "robust_zscore": robust_bundle["threshold_policy"],
        "autoencoder": autoencoder_bundle["threshold_policy"],
    }
    metric_rows = []
    for model_key, model_name in MODEL_LABELS.items():
        splits = split_stats[model_key]
        overall_anomalies = sum(values["anomalies"] for values in splits.values())
        split_rates = {
            split: values["anomalies"] / values["rows"]
            for split, values in splits.items()
        }
        daily_model = daily.loc[daily["model_key"].eq(model_key)]
        metric_rows.append(
            {
                "model_key": model_key,
                "model_name": model_name,
                "algorithm": MODEL_ALGORITHMS[model_key],
                "training_rows": training_stats[model_key]["training_rows"],
                "threshold": thresholds[model_key],
                "threshold_policy": threshold_policies[model_key],
                "rows": total_rows,
                "anomalies": overall_anomalies,
                "anomaly_rate": overall_anomalies / total_rows,
                "train_anomaly_rate": split_rates.get("train", 0.0),
                "validation_anomaly_rate": split_rates.get("validation", 0.0),
                "test_anomaly_rate": split_rates.get("test", 0.0),
                "test_minus_train_rate": split_rates.get("test", 0.0)
                - split_rates.get("train", 0.0),
                "daily_rate_std": float(daily_model["anomaly_rate"].std(ddof=0)),
                "training_seconds": training_stats[model_key]["training_seconds"],
                "scoring_seconds": score_seconds[model_key],
                "training_peak_rss_delta_mb": training_stats[model_key][
                    "training_peak_rss_delta_mb"
                ],
                "artifact_size_mb": _model_file_size_mb(model_paths[model_key]),
                "peak_gpu_memory_mb": training_stats[model_key].get(
                    "peak_gpu_memory_mb", 0.0
                ),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(MODEL_METRICS_PATH, index=False, encoding="utf-8")
    inference_peak_gpu_mb = (
        torch.cuda.max_memory_allocated(autoencoder_runtime.device) / 1024**2
        if autoencoder_runtime.device.type == "cuda"
        else 0.0
    )
    resources = {
        "chunk_size": chunksize,
        "full_pipeline_peak_rss_delta_mb": scoring_memory.delta_mb,
        "autoencoder_inference_peak_gpu_mb": inference_peak_gpu_mb,
        "autoencoder_device": str(autoencoder_runtime.device),
    }
    extra = {
        "rows": total_rows,
        "triple_anomaly_intersection": triple_intersection,
        "top_k": TOP_K,
        "resources": resources,
    }
    return extra, metrics, overlap, daily


def _write_markdown_report(
    summary: dict[str, Any], metrics: pd.DataFrame, overlap: pd.DataFrame
) -> None:
    lines = [
        "# 模型 A 三模型对比实验",
        "",
        "## 实验口径",
        "",
        "三种模型使用同一商用现网 KPI、相同 70/15/15 时间切分，阈值均为各自训练分数第 98 百分位。",
        "当前数据没有真实故障标签，因此以下结果只比较异常行为、稳定性和效率，不代表准确率排名。",
        "",
        "## 模型结果",
        "",
        "| 模型 | 异常候选 | 全量异常率 | 训练段 | 验证段 | 测试段 | 训练秒数 | 全量评分秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.model_name} | {row.anomalies:,} | {row.anomaly_rate:.2%} | "
            f"{row.train_anomaly_rate:.2%} | {row.validation_anomaly_rate:.2%} | "
            f"{row.test_anomaly_rate:.2%} | {row.training_seconds:.2f} | "
            f"{row.scoring_seconds:.2f} |"
        )
    lines.extend(
        [
            "",
            f"全量记录数：{summary['rows']:,}。三模型共同检出的异常候选："
            f"{summary['triple_anomaly_intersection']:,}。",
            "",
            "## 全量异常集合重合度",
            "",
            "| 模型 A | 模型 B | 交集 | 并集 | Jaccard |",
            "|---|---|---:|---:|---:|",
        ]
    )
    full_overlap = overlap.loc[overlap["scope"].eq("all_flagged_candidates")]
    for row in full_overlap.itertuples(index=False):
        lines.append(
            f"| {MODEL_LABELS[row.model_a]} | {MODEL_LABELS[row.model_b]} | "
            f"{row.intersection:,} | {row.union:,} | {row.jaccard:.3f} |"
        )
    lines.extend(["", f"> {summary['scientific_boundary']}", ""])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def train_model_a_benchmark(
    path: str | Path | None = None,
    *,
    autoencoder_epochs: int = 40,
    autoencoder_patience: int = 6,
) -> dict[str, Any]:
    source = resolve_source_path(path)
    development, audit = _load_development(source)
    train = (
        development.loc[development["split"].eq("train")]
        .sort_values(["timestamp", "base_station", "sector"])
        .reset_index(drop=True)
    )
    if len(train) < 1_000:
        raise ValueError("Model A benchmark requires at least 1,000 training rows")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train Model A before running the benchmark")

    training_stats: dict[str, dict[str, Any]] = {}
    with PeakRSSMonitor() as isolation_memory:
        isolation_stats = _fit_timed_isolation_forest(train)
    training_stats["isolation_forest"] = {
        **isolation_stats,
        "training_rows": len(train),
        "training_peak_rss_delta_mb": isolation_memory.delta_mb,
        "peak_gpu_memory_mb": 0.0,
    }

    with PeakRSSMonitor() as robust_memory:
        robust_bundle, robust_stats = fit_robust_zscore(train)
    training_stats["robust_zscore"] = {
        **robust_stats,
        "training_rows": len(train),
        "training_peak_rss_delta_mb": robust_memory.delta_mb,
        "peak_gpu_memory_mb": 0.0,
    }

    with PeakRSSMonitor() as autoencoder_memory:
        autoencoder_bundle, autoencoder_stats = train_autoencoder(
            train,
            epochs=autoencoder_epochs,
            patience=autoencoder_patience,
        )
    training_stats["autoencoder"] = {
        **autoencoder_stats,
        "training_rows": len(train),
        "training_peak_rss_delta_mb": autoencoder_memory.delta_mb,
    }
    pd.DataFrame(autoencoder_stats["history"]).to_csv(
        TRAINING_HISTORY_PATH, index=False, encoding="utf-8"
    )

    extra, metrics, overlap, daily = _score_full_dataset(
        source,
        audit,
        robust_bundle,
        autoencoder_bundle,
        training_stats,
    )
    summary: dict[str, Any] = {
        "analysis": "Model A unsupervised baseline comparison",
        "dataset": "Dataset_03_NR_3500",
        "source_file": str(source),
        "features": list(MODEL_FEATURES),
        "training_rows": len(train),
        "split_policy": audit["split_policy"],
        "threshold_policy": (
            "Each model uses its own 98th percentile chronological-training score; "
            "validation and test data do not tune thresholds."
        ),
        **extra,
        "has_ground_truth_labels": False,
        "scientific_boundary": (
            "商用 KPI 数据没有已确认故障标签。当前只能比较异常率、候选重合、"
            "时间稳定性和运行效率，不能据此判断哪个模型更准确。只有获得独立人工"
            "复核标签后，才会开放 Precision、Recall 和 F1。"
        ),
        "outputs": {
            "model_metrics": str(MODEL_METRICS_PATH),
            "overlap": str(OVERLAP_PATH),
            "daily": str(DAILY_PATH),
            "training_history": str(TRAINING_HISTORY_PATH),
            "scores": str(SCORES_PATH),
            "report": str(REPORT_PATH),
            "robust_model": str(ROBUST_MODEL_PATH),
            "autoencoder_model": str(AUTOENCODER_MODEL_PATH),
        },
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown_report(summary, metrics, overlap)
    return summary


def _weighted_binary_metrics(
    predictions: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | int | None]:
    raw = {
        "tp": int(((predictions == 1) & (truth == 1)).sum()),
        "fp": int(((predictions == 1) & (truth == 0)).sum()),
        "tn": int(((predictions == 0) & (truth == 0)).sum()),
        "fn": int(((predictions == 0) & (truth == 1)).sum()),
    }
    weighted = {
        "tp": float(weights[(predictions == 1) & (truth == 1)].sum()),
        "fp": float(weights[(predictions == 1) & (truth == 0)].sum()),
        "tn": float(weights[(predictions == 0) & (truth == 0)].sum()),
        "fn": float(weights[(predictions == 0) & (truth == 1)].sum()),
    }
    precision_denominator = weighted["tp"] + weighted["fp"]
    recall_denominator = weighted["tp"] + weighted["fn"]
    precision = (
        weighted["tp"] / precision_denominator if precision_denominator else None
    )
    recall = weighted["tp"] / recall_denominator if recall_denominator else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    accuracy = (weighted["tp"] + weighted["tn"]) / sum(weighted.values())
    return {
        **raw,
        "weighted_tp": weighted["tp"],
        "weighted_fp": weighted["fp"],
        "weighted_tn": weighted["tn"],
        "weighted_fn": weighted["fn"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def evaluate_benchmark_reviews(
    reviews: Iterable[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    all_reviews = list(reviews) if reviews is not None else list_model_a_reviews()
    selected = [
        row
        for row in all_reviews
        if row.get("queue_type") == "evaluation_sample"
        and row.get("ground_truth_label") in (0, 1)
        and all(feature in (row.get("source_snapshot") or {}) for feature in MODEL_FEATURES)
    ]
    counts = {
        prediction: sum(int(row["model_prediction"]) == prediction for row in selected)
        for prediction in (0, 1)
    }
    enough_labels = all(
        count >= MIN_REVIEWS_PER_STRATUM for count in counts.values()
    )
    metadata = {
        "confirmed_rows": len(selected),
        "reviewed_by_isolation_forest_prediction": counts,
        "minimum_per_stratum": MIN_REVIEWS_PER_STRATUM,
        "metrics_available": enough_labels,
        "scientific_note": (
            "只使用经过独立人工复核的分层随机评估样本；权重沿用原始 "
            "Isolation Forest 抽样层的总体规模。"
        ),
    }
    if not selected:
        return metadata, pd.DataFrame()

    feature_rows = [
        {feature: row["source_snapshot"].get(feature) for feature in MODEL_FEATURES}
        for row in selected
    ]
    data = pd.DataFrame(feature_rows)
    truth = np.asarray([int(row["ground_truth_label"]) for row in selected])
    isolation_predictions = np.asarray(
        [int(row["model_prediction"]) for row in selected]
    )
    robust_bundle = load_robust_zscore()
    autoencoder_bundle = load_autoencoder()
    robust_predictions = (
        robust_zscore_scores(data, robust_bundle) >= robust_bundle["threshold"]
    ).astype(int)
    autoencoder_runtime = create_autoencoder_runtime(autoencoder_bundle)
    autoencoder_predictions = (
        autoencoder_scores(data, autoencoder_runtime)
        >= autoencoder_bundle["threshold"]
    ).astype(int)

    weights = np.empty(len(selected), dtype=float)
    population_sizes: dict[int, float] = {}
    for row in selected:
        prediction = int(row["model_prediction"])
        population = row["source_snapshot"].get("population_stratum_size")
        if population is not None:
            population_sizes[prediction] = float(population)
    for index, row in enumerate(selected):
        prediction = int(row["model_prediction"])
        weights[index] = (
            population_sizes[prediction] / counts[prediction]
            if prediction in population_sizes
            else float(row.get("sampling_weight") or 1.0)
        )

    predictions = {
        "isolation_forest": isolation_predictions,
        "robust_zscore": robust_predictions,
        "autoencoder": autoencoder_predictions,
    }
    rows = []
    for model_key, values in predictions.items():
        metrics = _weighted_binary_metrics(values, truth, weights)
        if not enough_labels:
            for key in ["precision", "recall", "f1", "accuracy"]:
                metrics[key] = None
        rows.append(
            {
                "model_key": model_key,
                "model_name": MODEL_LABELS[model_key],
                "reviewed_rows": len(selected),
                **metrics,
            }
        )
    return metadata, pd.DataFrame(rows)


if __name__ == "__main__":
    print(json.dumps(train_model_a_benchmark(), ensure_ascii=False, indent=2))
