from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORES_PATH = PROJECT_ROOT / "reports" / "model_a_benchmark_scores.csv.gz"
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "model_a_benchmark_metrics.csv"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_a_fusion_ablation_summary.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_a_fusion_ablation_metrics.csv"
DAILY_PATH = PROJECT_ROOT / "reports" / "model_a_fusion_ablation_daily.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_a_fusion_ablation.md"

MODELS = ("isolation_forest", "robust_zscore", "autoencoder")
SHORT_NAMES = {
    "isolation_forest": "if",
    "robust_zscore": "rz",
    "autoencoder": "ae",
}
DISPLAY_NAMES = {
    "isolation_forest": "Isolation Forest",
    "robust_zscore": "Robust Z-score",
    "autoencoder": "Autoencoder",
}
REQUIRED_COLUMNS = {
    "timestamp",
    "split",
    *[f"{model}_score" for model in MODELS],
    *[f"{model}_is_anomaly" for model in MODELS],
}


def _score_method_key(models: tuple[str, ...]) -> str:
    return "score_mean_" + "_".join(SHORT_NAMES[model] for model in models)


def _percentile(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    ranks = np.searchsorted(reference, values, side="right")
    return (ranks / max(len(reference), 1)).astype(np.float32)


def _fit_score_fusions(
    train_scores: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    references = {
        model: np.sort(np.asarray(values, dtype=np.float32))
        for model, values in train_scores.items()
    }
    percentiles = np.column_stack(
        [_percentile(references[model], train_scores[model]) for model in MODELS]
    )
    thresholds = {}
    for size in (2, 3):
        for selected in combinations(MODELS, size):
            indexes = [MODELS.index(model) for model in selected]
            fused = percentiles[:, indexes].mean(axis=1)
            thresholds[_score_method_key(selected)] = float(np.quantile(fused, 0.98))
    return references, thresholds


def _method_definitions(thresholds: dict[str, float]) -> list[dict[str, Any]]:
    methods = [
        {
            "method_key": f"baseline_{model}",
            "family": "single_model_baseline",
            "models": (model,),
            "rule": "stored model threshold",
            "threshold": None,
        }
        for model in MODELS
    ]
    for size in (2, 3):
        for selected in combinations(MODELS, size):
            key = _score_method_key(selected)
            methods.append(
                {
                    "method_key": key,
                    "family": "percentile_score_fusion",
                    "models": selected,
                    "rule": "equal-weight mean of training-empirical score percentiles",
                    "threshold": thresholds[key],
                }
            )
    for first, second in combinations(MODELS, 2):
        pair = (first, second)
        pair_name = "_".join(SHORT_NAMES[model] for model in pair)
        for operator in ("or", "and"):
            methods.append(
                {
                    "method_key": f"vote_{pair_name}_{operator}",
                    "family": "pair_vote_fusion",
                    "models": pair,
                    "rule": operator.upper(),
                    "threshold": None,
                }
            )
    methods.extend(
        [
            {
                "method_key": "vote_any_1_of_3",
                "family": "three_model_vote_fusion",
                "models": MODELS,
                "rule": "at least 1 of 3",
                "threshold": 1,
            },
            {
                "method_key": "vote_majority_2_of_3",
                "family": "three_model_vote_fusion",
                "models": MODELS,
                "rule": "at least 2 of 3",
                "threshold": 2,
            },
            {
                "method_key": "vote_unanimous_3_of_3",
                "family": "three_model_vote_fusion",
                "models": MODELS,
                "rule": "3 of 3",
                "threshold": 3,
            },
        ]
    )
    return methods


def _predict_methods(
    chunk: pd.DataFrame,
    references: dict[str, np.ndarray],
    methods: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    flags = np.column_stack(
        [
            chunk[f"{model}_is_anomaly"].to_numpy(dtype=np.int8)
            for model in MODELS
        ]
    )
    votes = flags.sum(axis=1)
    score_percentiles = np.column_stack(
        [
            _percentile(
                references[model],
                chunk[f"{model}_score"].to_numpy(dtype=np.float32),
            )
            for model in MODELS
        ]
    )
    predictions: dict[str, np.ndarray] = {}
    for method in methods:
        key = method["method_key"]
        selected = method["models"]
        indexes = [MODELS.index(model) for model in selected]
        if method["family"] == "single_model_baseline":
            prediction = flags[:, indexes[0]].astype(bool)
        elif method["family"] == "percentile_score_fusion":
            prediction = (
                score_percentiles[:, indexes].mean(axis=1) >= method["threshold"]
            )
        elif method["family"] == "pair_vote_fusion":
            pair_flags = flags[:, indexes].astype(bool)
            prediction = (
                pair_flags.any(axis=1)
                if method["rule"] == "OR"
                else pair_flags.all(axis=1)
            )
        else:
            prediction = votes >= int(method["threshold"])
        predictions[key] = prediction.astype(np.int8)
    return predictions, votes


def _load_training_scores(
    score_path: Path, chunksize: int
) -> dict[str, np.ndarray]:
    train_parts: dict[str, list[np.ndarray]] = {model: [] for model in MODELS}
    usecols = ["split", *[f"{model}_score" for model in MODELS]]
    for chunk in pd.read_csv(score_path, usecols=usecols, chunksize=chunksize):
        train = chunk.loc[chunk["split"].eq("train")]
        for model in MODELS:
            train_parts[model].append(
                train[f"{model}_score"].to_numpy(dtype=np.float32)
            )
    train_scores = {
        model: np.concatenate(parts) if parts else np.array([], dtype=np.float32)
        for model, parts in train_parts.items()
    }
    if min((len(values) for values in train_scores.values()), default=0) < 100:
        raise ValueError("Fusion ablation requires at least 100 chronological train rows")
    return train_scores


def _component_times(metrics_path: Path) -> dict[str, float]:
    if not metrics_path.exists():
        return {model: 0.0 for model in MODELS}
    metrics = pd.read_csv(metrics_path)
    return {
        str(row.model_key): float(row.scoring_seconds)
        for row in metrics.itertuples(index=False)
        if str(row.model_key) in MODELS
    }


def _write_markdown(summary: dict[str, Any], metrics: pd.DataFrame, path: Path) -> None:
    lines = [
        "# 模型 A 融合消融实验",
        "",
        "## 实验口径",
        "",
        "3 个原始单模型、4 个训练百分位分数融合、6 个两两投票和 3 个三模型投票共 16 组。",
        "融合阈值仅由时间靠前的训练段确定，验证与测试段没有参与调参。",
        "商用 KPI 没有故障真值，因此本报告不计算 Precision、Recall、F1 或 Accuracy。",
        "",
        "| 方法 | 家族 | 候选数 | 候选率 | 训练段 | 验证段 | 测试段 | 测试-训练 | 日波动 | 两模型以上支持率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.method_key} | {row.family} | {row.anomalies:,} | "
            f"{row.anomaly_rate:.2%} | {row.train_anomaly_rate:.2%} | "
            f"{row.validation_anomaly_rate:.2%} | {row.test_anomaly_rate:.2%} | "
            f"{row.test_minus_train_rate:+.2%} | {row.daily_rate_std:.3%} | "
            f"{row.two_plus_support_rate:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            summary["scientific_boundary"],
            "",
            "- `vote_any_1_of_3` 是高召回候选池，但候选量最大。",
            "- `vote_majority_2_of_3` 是共识复核池，要求至少两个算法同意。",
            "- `vote_unanimous_3_of_3` 最保守，只保留三算法共同候选。",
            "- 分数融合可能发现单个模型阈值外、但多个模型同时偏高的记录。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_model_a_fusion_ablation(
    score_path: str | Path = DEFAULT_SCORES_PATH,
    *,
    output_directory: str | Path | None = None,
    baseline_metrics_path: str | Path = BASELINE_METRICS_PATH,
    chunksize: int = 100_000,
) -> dict[str, Any]:
    source = Path(score_path)
    if not source.exists():
        raise FileNotFoundError(f"Model A score file not found: {source}")
    header = set(pd.read_csv(source, nrows=0).columns)
    missing = sorted(REQUIRED_COLUMNS - header)
    if missing:
        raise ValueError(f"Model A score file is missing columns: {missing}")

    output_root = Path(output_directory) if output_directory else PROJECT_ROOT / "reports"
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / SUMMARY_PATH.name
    metrics_path = output_root / METRICS_PATH.name
    daily_path = output_root / DAILY_PATH.name
    report_path = output_root / REPORT_PATH.name

    started = time.perf_counter()
    train_scores = _load_training_scores(source, chunksize)
    references, thresholds = _fit_score_fusions(train_scores)
    training_rows = len(next(iter(train_scores.values())))
    del train_scores
    methods = _method_definitions(thresholds)
    method_lookup = {item["method_key"]: item for item in methods}
    method_keys = list(method_lookup)
    overlaps = {
        key: {"intersection": 0, "union": 0, "vote_sum": 0, "two_plus": 0}
        for key in method_keys
    }
    fusion_seconds = {key: 0.0 for key in method_keys}
    daily_parts = []
    usecols = sorted(REQUIRED_COLUMNS)

    for chunk in pd.read_csv(source, usecols=usecols, chunksize=chunksize):
        chunk_started = time.perf_counter()
        predictions, votes = _predict_methods(chunk, references, methods)
        chunk_elapsed = time.perf_counter() - chunk_started
        for key in method_keys:
            fusion_seconds[key] += chunk_elapsed / len(method_keys)

        any_candidate = votes >= 1
        for key, values in predictions.items():
            selected = values.astype(bool)
            overlaps[key]["intersection"] += int(np.logical_and(selected, any_candidate).sum())
            overlaps[key]["union"] += int(np.logical_or(selected, any_candidate).sum())
            overlaps[key]["vote_sum"] += int(votes[selected].sum())
            overlaps[key]["two_plus"] += int(np.logical_and(selected, votes >= 2).sum())

        daily_source = pd.DataFrame(predictions)
        daily_source["date"] = pd.to_datetime(
            chunk["timestamp"], errors="coerce"
        ).dt.date.astype(str).to_numpy()
        daily_source["split"] = chunk["split"].astype(str).to_numpy()
        daily_parts.append(
            daily_source.groupby(["date", "split"], as_index=False, observed=True).agg(
                rows=(method_keys[0], "size"),
                **{key: (key, "sum") for key in method_keys},
            )
        )

    daily_wide = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby(["date", "split"], as_index=False, observed=True)
        .sum(numeric_only=True)
        .sort_values(["date", "split"])
    )
    daily_frames = []
    for key in method_keys:
        frame = daily_wide[["date", "split", "rows", key]].rename(
            columns={key: "anomalies"}
        )
        frame["method_key"] = key
        frame["anomaly_rate"] = frame["anomalies"] / frame["rows"]
        daily_frames.append(frame)
    daily = pd.concat(daily_frames, ignore_index=True)
    daily.to_csv(daily_path, index=False, encoding="utf-8")

    component_times = _component_times(Path(baseline_metrics_path))
    any_candidates = int(
        daily.loc[daily["method_key"].eq("vote_any_1_of_3"), "anomalies"].sum()
    )
    rows = []
    for key in method_keys:
        method = method_lookup[key]
        current = daily.loc[daily["method_key"].eq(key)]
        split_rows = current.groupby("split", observed=True)[["rows", "anomalies"]].sum()

        def split_rate(name: str) -> float:
            if name not in split_rows.index:
                return 0.0
            return float(split_rows.loc[name, "anomalies"] / split_rows.loc[name, "rows"])

        anomalies = int(current["anomalies"].sum())
        total_rows = int(current["rows"].sum())
        overlap = overlaps[key]
        daily_std = float(current["anomaly_rate"].std(ddof=0))
        daily_mean = float(current["anomaly_rate"].mean())
        train_rate = split_rate("train")
        test_rate = split_rate("test")
        rows.append(
            {
                "method_key": key,
                "family": method["family"],
                "models": "+".join(method["models"]),
                "component_count": len(method["models"]),
                "rule": method["rule"],
                "threshold": method["threshold"],
                "rows": total_rows,
                "anomalies": anomalies,
                "anomaly_rate": anomalies / total_rows,
                "train_anomaly_rate": train_rate,
                "validation_anomaly_rate": split_rate("validation"),
                "test_anomaly_rate": test_rate,
                "test_minus_train_rate": test_rate - train_rate,
                "daily_rate_std": daily_std,
                "daily_rate_cv": daily_std / daily_mean if daily_mean else 0.0,
                "candidate_reduction_vs_any": (
                    1.0 - anomalies / any_candidates if any_candidates else 0.0
                ),
                "jaccard_with_any": (
                    overlap["intersection"] / overlap["union"]
                    if overlap["union"]
                    else 0.0
                ),
                "mean_base_votes_among_candidates": (
                    overlap["vote_sum"] / anomalies if anomalies else 0.0
                ),
                "two_plus_support_rate": (
                    overlap["two_plus"] / anomalies if anomalies else 0.0
                ),
                "component_scoring_seconds": sum(
                    component_times.get(model, 0.0) for model in method["models"]
                ),
                "fusion_compute_seconds": fusion_seconds[key],
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(metrics_path, index=False, encoding="utf-8")

    full_score = metrics.loc[metrics["method_key"].eq("score_mean_if_rz_ae")].iloc[0]
    majority = metrics.loc[metrics["method_key"].eq("vote_majority_2_of_3")].iloc[0]
    unanimous = metrics.loc[metrics["method_key"].eq("vote_unanimous_3_of_3")].iloc[0]
    summary = {
        "analysis": "Model A complete unsupervised fusion ablation",
        "source_file": str(source),
        "rows": int(metrics.iloc[0]["rows"]),
        "training_rows": training_rows,
        "method_count": len(metrics),
        "families": metrics.groupby("family").size().astype(int).to_dict(),
        "threshold_scope": (
            "score-fusion thresholds use only chronological train rows at the 98th percentile"
        ),
        "has_ground_truth_labels": False,
        "selected_operating_views": {
            "balanced_score_view": {
                "method": "score_mean_if_rz_ae",
                "candidates": int(full_score["anomalies"]),
                "test_minus_train_rate": float(full_score["test_minus_train_rate"]),
            },
            "consensus_review_queue": {
                "method": "vote_majority_2_of_3",
                "candidates": int(majority["anomalies"]),
                "candidate_reduction_vs_any": float(
                    majority["candidate_reduction_vs_any"]
                ),
            },
            "strict_consensus_queue": {
                "method": "vote_unanimous_3_of_3",
                "candidates": int(unanimous["anomalies"]),
            },
        },
        "elapsed_seconds": time.perf_counter() - started,
        "scientific_boundary": (
            "No confirmed fault labels are available. This ablation compares candidate "
            "volume, temporal drift, stability, consensus and compute cost; it cannot "
            "identify the most accurate fusion rule or report Precision/Recall/F1."
        ),
        "outputs": {
            "metrics": str(metrics_path),
            "daily": str(daily_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(summary, metrics, report_path)
    return summary
