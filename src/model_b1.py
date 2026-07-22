import json
import hashlib
import time
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.probability_calibration import (
    apply_sigmoid_calibrator,
    load_model_b1_calibration,
)
from src.temporal_evaluation import apply_k_of_n, event_metrics, event_summary

from src.spotlight_full_adapter import (
    SOURCE_CLASSES,
    UI_SAMPLE_PATH,
    prepare_full_spotlight_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model_b1_spotlight_deploy.joblib"
EVALUATION_MODEL_PATH = PROJECT_ROOT / "models" / "model_b1_spotlight_eval.joblib"
CHALLENGER_MODEL_PATH = PROJECT_ROOT / "models" / "model_b1_challenger_eval.joblib"
ARTIFACT_MANIFEST_PATH = PROJECT_ROOT / "models" / "model_b1_artifact_manifest.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_b1_spotlight_summary.json"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "model_b1_spotlight_predictions.csv"
OOF_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "model_b1_oof_predictions.csv.gz"
ALGORITHM_BENCHMARK_PATH = PROJECT_ROOT / "reports" / "model_b1_algorithm_benchmark.csv"
PERSISTENCE_BENCHMARK_PATH = PROJECT_ROOT / "reports" / "model_b1_persistence_benchmark.csv"
EXTERNAL_CHALLENGER_PATH = PROJECT_ROOT / "reports" / "model_b1_external_challenger.csv"
RUN_METRICS_PATH = PROJECT_ROOT / "reports" / "model_b1_run_metrics.csv"
EVENT_METRICS_PATH = PROJECT_ROOT / "reports" / "model_b1_event_metrics.json"
SCENARIO_METRICS_PATH = PROJECT_ROOT / "reports" / "model_b1_scenario_metrics.csv"
CONFUSION_PATH = PROJECT_ROOT / "reports" / "model_b1_confusion_matrices.csv"
FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "model_b1_feature_importance.csv"
SOURCE_METRICS_PATH = PROJECT_ROOT / "reports" / "model_b1_source_metrics.csv"
SOURCE_CONFUSION_PATH = PROJECT_ROOT / "reports" / "model_b1_source_confusion.csv"

FAULT_TYPE_BY_SOURCE = {
    "platform": "spotlight_platform_anomaly",
    "radio": "spotlight_radio_anomaly",
    "network": "spotlight_network_anomaly",
    "mixed": "spotlight_mixed_anomaly",
}
TEMPORAL_WINDOWS = (16, 64)
TEMPORAL_FEATURES_PER_MODALITY = 10
SOURCE_CONFIDENCE_THRESHOLD = 0.60
BENCHMARK_CANDIDATES = (
    ("random_forest_base", "random_forest", "base"),
    ("random_forest_temporal", "random_forest", "temporal"),
    ("extra_trees_temporal", "extra_trees", "temporal"),
    ("hist_gradient_boosting_temporal", "hist_gradient_boosting", "temporal"),
)
ALGORITHM_LABELS = {
    "random_forest": "RandomForestClassifier",
    "extra_trees": "ExtraTreesClassifier",
    "hist_gradient_boosting": "HistGradientBoostingClassifier",
}


def build_model_b1(
    random_state: int = 42,
    algorithm: str = "random_forest",
    compact: bool = False,
) -> Pipeline:
    if algorithm == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=140 if compact else 300,
            max_depth=22 if compact else 26,
            min_samples_leaf=3,
            max_features="sqrt",
            max_samples=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
    elif algorithm == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=170 if compact else 340,
            max_depth=24 if compact else 30,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
    elif algorithm == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=90 if compact else 150,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown Model B1 algorithm: {algorithm}")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    )


def build_legacy_model_b1(random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=24,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    max_samples=0.8,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _fit_with_run_weights(
    model: Pipeline,
    data: pd.DataFrame,
    features: list[str],
    target: str,
) -> Pipeline:
    weights = _run_balanced_weights(data, target)
    model.fit(data[features], data[target], model__sample_weight=weights)
    return model


def _run_balanced_weights(data: pd.DataFrame, target: str = "label") -> np.ndarray:
    if data.empty:
        return np.array([], dtype=float)
    groups = (
        data["run_id"].astype(str)
        if "run_id" in data
        else pd.Series("input", index=data.index)
    )
    run_sizes = groups.value_counts()
    weights = groups.map((1.0 / run_sizes).to_dict()).to_numpy(
        dtype=float, copy=True
    )
    targets = data[target].astype(str).to_numpy()
    classes = np.unique(targets)
    for value in classes:
        mask = targets == value
        total = float(weights[mask].sum())
        if total > 0:
            weights[mask] *= 1.0 / (len(classes) * total)
    weights *= len(weights) / weights.sum()
    return weights


def _temporal_feature_scores(
    training: pd.DataFrame,
    base_features: list[str],
) -> pd.DataFrame:
    rows = []
    labels = training["label"].astype(int)
    for modality in ["platform", "radio"]:
        candidates = [
            name for name in base_features if name.startswith(f"{modality}__")
        ]
        if not candidates:
            continue
        values = training[candidates]
        normal_median = values.loc[labels.eq(0)].median()
        anomaly_median = values.loc[labels.eq(1)].median()
        spread = values.quantile(0.75) - values.quantile(0.25)
        fallback = values.abs().median().mul(1e-6).add(1e-6)
        effect = anomaly_median.sub(normal_median).abs().div(spread.abs() + fallback)
        coverage = values.notna().mean()
        score = effect.replace([np.inf, -np.inf], np.nan).fillna(0.0) * np.sqrt(
            coverage
        )
        rows.extend(
            {
                "feature": name,
                "modality": modality,
                "training_effect_score": float(score[name]),
                "training_coverage": float(coverage[name]),
            }
            for name in candidates
        )
    return pd.DataFrame(rows)


def select_temporal_base_features(
    training: pd.DataFrame,
    base_features: list[str],
    per_modality: int = TEMPORAL_FEATURES_PER_MODALITY,
) -> tuple[list[str], pd.DataFrame]:
    scores = _temporal_feature_scores(training, base_features)
    selected = (
        scores.sort_values(
            ["modality", "training_effect_score"], ascending=[True, False]
        )
        .groupby("modality", sort=False)
        .head(per_modality)["feature"]
        .tolist()
    )
    quality_features = [
        name for name in base_features if name.startswith("quality__")
    ]
    return [*selected, *quality_features], scores


def add_temporal_features(
    data: pd.DataFrame,
    temporal_base_features: list[str],
    windows: tuple[int, ...] = TEMPORAL_WINDOWS,
) -> tuple[pd.DataFrame, list[str]]:
    result = data.copy()
    for feature in temporal_base_features:
        if feature not in result:
            result[feature] = np.nan
    sort_columns = ["timestamp"]
    if "run_id" in result:
        sort_columns.insert(0, "run_id")
    result = result.sort_values(sort_columns).reset_index(drop=True)
    groups = (
        result["run_id"].astype(str)
        if "run_id" in result
        else pd.Series("input", index=result.index)
    )
    selected = result[temporal_base_features].astype("float32")
    grouped = selected.groupby(groups, sort=False)
    blocks = []
    derived_features = []

    delta = grouped.diff().astype("float32")
    delta.columns = [f"temporal__delta1__{name}" for name in delta.columns]
    blocks.append(delta)
    derived_features.extend(delta.columns.tolist())

    for window in windows:
        minimum = max(2, window // 4)
        rolling = grouped.rolling(window, min_periods=minimum)
        mean = rolling.mean().reset_index(level=0, drop=True).astype("float32")
        mean.columns = [
            f"temporal__mean{window}__{name}" for name in mean.columns
        ]
        std = rolling.std(ddof=0).reset_index(level=0, drop=True).astype("float32")
        std.columns = [f"temporal__std{window}__{name}" for name in std.columns]
        shifted = grouped.shift(window - 1)
        slope = ((selected - shifted) / max(1, window - 1)).astype("float32")
        slope.columns = [
            f"temporal__slope{window}__{name}" for name in slope.columns
        ]
        blocks.extend([mean, std, slope])
        derived_features.extend([*mean.columns, *std.columns, *slope.columns])

    return pd.concat([result, *blocks], axis=1), derived_features


def load_model_b1(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model B1 is not trained: {path}. Run scripts/train_real_models.py."
        )
    return joblib.load(path)


def _safe_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _calibrate_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        labels, scores, sample_weight=sample_weight
    )
    if not len(thresholds):
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    eligible = (thresholds >= 0.05) & (thresholds <= 0.80)
    if eligible.any():
        eligible_indices = np.flatnonzero(eligible)
        return float(thresholds[eligible_indices[np.argmax(f1[eligible])]])
    return float(thresholds[np.argmax(f1)])


def _f1_from_confusion(
    labels: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    values = (
        np.ones(len(labels), dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    true_positive = values[(labels == 1) & (predictions == 1)].sum()
    false_positive = values[(labels == 0) & (predictions == 1)].sum()
    false_negative = values[(labels == 1) & (predictions == 0)].sum()
    denominator = 2 * true_positive + false_positive + false_negative
    return float(2 * true_positive / denominator) if denominator else 0.0


def _calibrate_composite_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    run_balanced_weights: np.ndarray,
) -> tuple[float, dict]:
    quantiles = np.quantile(scores, np.linspace(0.01, 0.99, 199))
    candidates = np.unique(
        np.clip(np.r_[quantiles, 0.05, 0.10, 0.20, 0.30, 0.50], 0.05, 0.80)
    )
    rows = []
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int8)
        weighted_f1 = _f1_from_confusion(
            labels, predictions, run_balanced_weights
        )
        row_f1 = _f1_from_confusion(labels, predictions)
        objective = (
            2 * weighted_f1 * row_f1 / (weighted_f1 + row_f1)
            if weighted_f1 + row_f1
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "weighted_f1": weighted_f1,
                "row_f1": row_f1,
                "selection_objective": objective,
            }
        )
    best = max(
        rows,
        key=lambda item: (
            item["selection_objective"],
            item["row_f1"],
            item["weighted_f1"],
        ),
    )
    return float(best["threshold"]), best


def _binary_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
        sample_weight=sample_weight,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
        sample_weight=sample_weight,
    )
    return {
        "rows": int(len(labels)),
        "positive_rows": int(labels.sum()),
        "negative_rows": int((labels == 0).sum()),
        "accuracy": float(
            accuracy_score(labels, predictions, sample_weight=sample_weight)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels, predictions, sample_weight=sample_weight
            )
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "roc_auc": (
            float(roc_auc_score(labels, scores, sample_weight=sample_weight))
            if len(np.unique(labels)) >= 2
            else None
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
        "label_order": ["normal", "anomaly"],
    }


def _run_folds(
    data: pd.DataFrame,
    n_splits: int = 3,
    random_state: int = 42,
) -> list[set[str]]:
    run_labels = data.groupby("run_id", sort=False)["label"].max()
    normal_runs = run_labels.loc[run_labels.eq(0)].index.to_numpy(dtype=object)
    anomaly_runs = run_labels.loc[run_labels.eq(1)].index.to_numpy(dtype=object)
    if len(anomaly_runs) < n_splits or len(normal_runs) < n_splits:
        raise ValueError("Not enough independent runs for grouped cross-validation")
    generator = np.random.default_rng(random_state)
    generator.shuffle(normal_runs)
    generator.shuffle(anomaly_runs)
    folds = [set() for _ in range(n_splits)]
    for run_ids in [normal_runs, anomaly_runs]:
        for index, run_id in enumerate(run_ids):
            folds[index % n_splits].add(str(run_id))
    return folds


def _sample_fit_rows(
    data: pd.DataFrame,
    maximum_rows_per_run: int = 900,
    random_state: int = 42,
) -> pd.DataFrame:
    sampled_indices = []
    for offset, (_, index) in enumerate(
        data.groupby("run_id", sort=False).groups.items()
    ):
        index = np.asarray(list(index), dtype=int)
        if len(index) <= maximum_rows_per_run:
            sampled_indices.append(index)
            continue
        run_labels = data.loc[index, "label"].to_numpy(dtype=int)
        positives = index[run_labels == 1]
        negatives = index[run_labels == 0]
        generator = np.random.default_rng(random_state + offset)
        if not len(positives):
            sampled_indices.append(
                generator.choice(negatives, maximum_rows_per_run, replace=False)
            )
            continue
        positive_count = min(len(positives), maximum_rows_per_run // 2)
        negative_count = maximum_rows_per_run - positive_count
        sampled_indices.append(
            np.r_[
                generator.choice(positives, positive_count, replace=False),
                generator.choice(
                    negatives, min(negative_count, len(negatives)), replace=False
                ),
            ]
        )
    selected = np.sort(np.concatenate(sampled_indices))
    return data.loc[selected]


def _oof_scores(
    training: pd.DataFrame,
    features: list[str],
    algorithm: str,
    folds: list[set[str]],
) -> tuple[np.ndarray, list[dict]]:
    scores = np.full(len(training), np.nan, dtype=float)
    fold_rows = []
    for fold_index, validation_runs in enumerate(folds, start=1):
        validation_mask = training["run_id"].isin(validation_runs).to_numpy()
        columns = list(dict.fromkeys(["run_id", "label", *features]))
        fit_pool = training.loc[~validation_mask, columns]
        fit_data = _sample_fit_rows(
            fit_pool, random_state=42 + fold_index * 100
        )
        model = build_model_b1(
            random_state=42 + fold_index,
            algorithm=algorithm,
            compact=True,
        )
        started = time.perf_counter()
        _fit_with_run_weights(model, fit_data, features, "label")
        scores[validation_mask] = model.predict_proba(
            training.loc[validation_mask, features]
        )[:, 1]
        fold_rows.append(
            {
                "algorithm": algorithm,
                "fold": fold_index,
                "fit_runs": int(fit_data["run_id"].nunique()),
                "validation_runs": int(validation_mask.sum() > 0 and len(validation_runs)),
                "fit_rows": len(fit_data),
                "validation_rows": int(validation_mask.sum()),
                "training_seconds": round(time.perf_counter() - started, 3),
            }
        )
        del model, fit_pool, fit_data
        gc.collect()
    if np.isnan(scores).any():
        raise AssertionError("Grouped OOF scoring did not cover every training row")
    return scores, fold_rows


def _benchmark_algorithms(
    training: pd.DataFrame,
    base_features: list[str],
    temporal_features: list[str],
) -> tuple[str, str, list[str], float, np.ndarray, pd.DataFrame, pd.DataFrame]:
    folds = _run_folds(training)
    labels = training["label"].to_numpy(dtype=int)
    weights = _run_balanced_weights(training)
    benchmark_rows = []
    fold_rows = []
    score_by_candidate = {}
    threshold_by_candidate = {}
    features_by_candidate = {}
    algorithm_by_candidate = {}
    for candidate, algorithm, feature_set in BENCHMARK_CANDIDATES:
        features = (
            base_features
            if feature_set == "base"
            else [*base_features, *temporal_features]
        )
        scores, algorithm_folds = _oof_scores(training, features, algorithm, folds)
        threshold, calibration = _calibrate_composite_threshold(
            labels, scores, weights
        )
        predictions = (scores >= threshold).astype(np.int8)
        weighted = _binary_metrics(labels, predictions, scores, weights)
        unweighted = _binary_metrics(labels, predictions, scores)
        benchmark_rows.append(
            {
                "candidate": candidate,
                "algorithm": algorithm,
                "algorithm_label": ALGORITHM_LABELS[algorithm],
                "feature_set": feature_set,
                "feature_count": len(features),
                "threshold": threshold,
                "selection_objective": calibration["selection_objective"],
                "weighted_precision": weighted["precision"],
                "weighted_recall": weighted["recall"],
                "weighted_f1": weighted["f1"],
                "weighted_roc_auc": weighted["roc_auc"],
                "row_f1": unweighted["f1"],
                "row_roc_auc": unweighted["roc_auc"],
            }
        )
        fold_rows.extend(
            {**row, "candidate": candidate, "feature_set": feature_set}
            for row in algorithm_folds
        )
        score_by_candidate[candidate] = scores
        threshold_by_candidate[candidate] = threshold
        features_by_candidate[candidate] = features
        algorithm_by_candidate[candidate] = algorithm
    benchmark = pd.DataFrame(benchmark_rows).sort_values(
        ["selection_objective", "row_f1", "weighted_f1"], ascending=False
    )
    winner = str(benchmark.iloc[0]["candidate"])
    return (
        winner,
        algorithm_by_candidate[winner],
        features_by_candidate[winner],
        float(threshold_by_candidate[winner]),
        score_by_candidate[winner],
        benchmark.reset_index(drop=True),
        pd.DataFrame(fold_rows),
    )


def _tune_persistence(
    training: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> tuple[dict, pd.DataFrame]:
    labels = training["label"].to_numpy(dtype=int)
    weights = _run_balanced_weights(training)
    raw = (scores >= threshold).astype(np.int8)
    rows = []
    for window, required in [(1, 1), (3, 2), (5, 3), (10, 7)]:
        predictions = apply_k_of_n(
            raw, training["run_id"].astype(str), window, required
        )
        metrics = _binary_metrics(labels, predictions, scores, weights)
        row_f1 = _f1_from_confusion(labels, predictions)
        objective = (
            2 * metrics["f1"] * row_f1 / (metrics["f1"] + row_f1)
            if metrics["f1"] + row_f1
            else 0.0
        )
        false_positive_weight = float(
            weights[(labels == 0) & (predictions == 1)].sum()
        )
        rows.append(
            {
                "window": window,
                "required": required,
                "weighted_precision": metrics["precision"],
                "weighted_recall": metrics["recall"],
                "weighted_f1": metrics["f1"],
                "row_f1": row_f1,
                "selection_objective": objective,
                "weighted_false_positive_mass": false_positive_weight,
            }
        )
    candidates = pd.DataFrame(rows).sort_values(
        ["selection_objective", "weighted_false_positive_mass"],
        ascending=[False, True],
    )
    winner = candidates.iloc[0]
    return {
        "window": int(winner["window"]),
        "required": int(winner["required"]),
        "policy": "causal k-of-n within each experiment run",
    }, candidates.reset_index(drop=True)


def _per_run_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run_id, run in scored.groupby("run_id", sort=False):
        labels = run["label"].to_numpy(dtype=int)
        predictions = run["ml_is_anomaly"].to_numpy(dtype=int)
        scores = run["ml_anomaly_score"].to_numpy(dtype=float)
        metrics = _binary_metrics(labels, predictions, scores)
        matrix = np.asarray(metrics.pop("confusion_matrix"))
        metrics.pop("label_order")
        rows.append(
            {
                "run_id": run_id,
                "scenario": str(run["scenario"].iloc[0]),
                **metrics,
                "false_positive_rows": int(matrix[0, 1]),
                "false_negative_rows": int(matrix[1, 0]),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_f1_by_run(
    scored: pd.DataFrame,
    iterations: int = 500,
    random_state: int = 42,
) -> dict:
    counts = []
    for _, run in scored.groupby("run_id", sort=False):
        labels = run["label"].to_numpy(dtype=int)
        predictions = run["ml_is_anomaly"].to_numpy(dtype=int)
        counts.append(
            np.array(
                [
                    int(((labels == 1) & (predictions == 1)).sum()),
                    int(((labels == 0) & (predictions == 1)).sum()),
                    int(((labels == 1) & (predictions == 0)).sum()),
                ],
                dtype=float,
            )
        )
    matrix = np.vstack(counts)
    generator = np.random.default_rng(random_state)
    values = []
    for _ in range(iterations):
        sampled = matrix[generator.integers(0, len(matrix), len(matrix))].sum(axis=0)
        true_positive, false_positive, false_negative = sampled
        denominator = 2 * true_positive + false_positive + false_negative
        values.append(2 * true_positive / denominator if denominator else 0.0)
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {
        "method": "experiment-run bootstrap",
        "iterations": iterations,
        "f1_95pct_lower": float(lower),
        "f1_95pct_upper": float(upper),
    }


def evaluate_scenarios(
    test_data: pd.DataFrame,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    evaluated = test_data[["scenario", "label"]].copy()
    evaluated["prediction"] = predictions
    evaluated["score"] = scores
    metric_rows = []
    confusion_rows = []
    for scenario in ["overall", *SOURCE_CLASSES]:
        frame = evaluated if scenario == "overall" else evaluated.loc[
            evaluated["scenario"].eq(scenario)
        ]
        if frame.empty:
            continue
        metrics = _binary_metrics(
            frame["label"].to_numpy(dtype=int),
            frame["prediction"].to_numpy(dtype=int),
            frame["score"].to_numpy(dtype=float),
        )
        metric_rows.append(
            {key: value for key, value in metrics.items() if key not in {"confusion_matrix", "label_order"}}
            | {"scenario": scenario}
        )
        for actual_index, actual in enumerate(["normal", "anomaly"]):
            for predicted_index, predicted in enumerate(["normal", "anomaly"]):
                confusion_rows.append(
                    {
                        "scenario": scenario,
                        "actual": actual,
                        "predicted": predicted,
                        "count": metrics["confusion_matrix"][actual_index][predicted_index],
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(confusion_rows)


def evaluate_source_classifier(
    model: Pipeline,
    test_data: pd.DataFrame,
    features: list[str],
    source_run_counts: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels = test_data["source_label"].astype(str).to_numpy()
    predictions = model.predict(test_data[features])
    probabilities = model.predict_proba(test_data[features])
    class_indices = {
        str(label): index for index, label in enumerate(model.classes_)
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=SOURCE_CLASSES,
        zero_division=0,
    )
    metric_rows = []
    for index, source in enumerate(SOURCE_CLASSES):
        if source_run_counts.get(source, 0) < 2:
            status = "not_estimable_single_official_run"
        elif support[index] == 0:
            status = "not_present_in_held_out_source_test"
        else:
            status = "independent_held_out_run"
        auc = None
        if source in class_indices:
            binary_target = (labels == source).astype(int)
            auc = _safe_roc_auc(
                binary_target,
                probabilities[:, class_indices[source]],
            )
        metric_rows.append(
            {
                "source": source,
                "evaluation_status": status,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "roc_auc_ovr": auc,
            }
        )

    matrix = confusion_matrix(labels, predictions, labels=SOURCE_CLASSES)
    confusion_rows = [
        {
            "actual": actual,
            "predicted": predicted,
            "count": int(matrix[actual_index, predicted_index]),
        }
        for actual_index, actual in enumerate(SOURCE_CLASSES)
        for predicted_index, predicted in enumerate(SOURCE_CLASSES)
    ]
    overall = {
        "rows": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(
            precision_recall_fscore_support(
                labels, predictions, average="macro", zero_division=0
            )[2]
        ),
        "label_order": SOURCE_CLASSES,
        "confusion_matrix": matrix.tolist(),
    }
    return pd.DataFrame(metric_rows), pd.DataFrame(confusion_rows), overall


def _prepare_scoring_frame(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if "timestamp" not in data:
        raise ValueError("SpotLight input is missing timestamp")
    timestamp_frame = pd.DataFrame(
        {"timestamp": pd.to_datetime(data["timestamp"], errors="coerce")}
    )
    if set(features).issubset(data.columns):
        feature_frame = data[features].apply(pd.to_numeric, errors="coerce")
    else:
        safe_columns = {
            str(name).replace("\x01", "_"): name for name in data.columns
        }
        values = {}
        for feature in features:
            modality, raw_name = feature.split("__", 1)
            source_name = (
                safe_columns.get(raw_name)
                if modality in {"platform", "radio"}
                else None
            )
            values[feature] = (
                pd.to_numeric(data[source_name], errors="coerce")
                if source_name is not None
                else np.nan
            )
        feature_frame = pd.DataFrame(values, index=data.index)
    if "quality__radio_matched" in features:
        if "quality__radio_matched" in data:
            feature_frame["quality__radio_matched"] = pd.to_numeric(
                data["quality__radio_matched"], errors="coerce"
            ).fillna(0.0)
        else:
            radio_features = [
                name for name in features if name.startswith("radio__")
            ]
            feature_frame["quality__radio_matched"] = (
                feature_frame[radio_features].notna().any(axis=1).astype("float32")
                if radio_features
                else 0.0
            )
    metadata_names = [
        name
        for name in [
            "label",
            "source_label",
            "scenario",
            "run_id",
            "run_kind",
            "binary_split",
            "source_split",
        ]
        if name in data
    ]
    metadata = data[metadata_names].reset_index(drop=True)
    result = pd.concat(
        [
            timestamp_frame.reset_index(drop=True),
            feature_frame.reset_index(drop=True),
            metadata,
        ],
        axis=1,
    )
    return result.dropna(subset=["timestamp"]).reset_index(drop=True)


def score_model_b1_frame(
    data: pd.DataFrame,
    bundle: dict | None = None,
) -> pd.DataFrame:
    bundle = bundle or load_model_b1()
    base_features = bundle.get("base_features", bundle["features"])
    result = _prepare_scoring_frame(data, base_features)
    temporal_base_features = bundle.get("temporal_base_features", [])
    temporal_windows = tuple(bundle.get("temporal_windows", []))
    if temporal_base_features and temporal_windows:
        result, _ = add_temporal_features(
            result, temporal_base_features, temporal_windows
        )
    for feature in bundle["features"]:
        if feature not in result:
            result[feature] = np.nan
    anomaly_model = bundle.get("anomaly_pipeline", bundle.get("pipeline"))
    source_model = bundle.get("source_pipeline")
    scores = anomaly_model.predict_proba(result[bundle["features"]])[:, 1]
    threshold = float(bundle.get("threshold", 0.5))
    raw_anomaly_flags = (scores >= threshold).astype("int8")
    persistence = bundle.get("persistence", {"window": 1, "required": 1})
    groups = (
        result["run_id"].astype(str)
        if "run_id" in result
        else pd.Series("input", index=result.index)
    )
    anomaly_flags = apply_k_of_n(
        raw_anomaly_flags,
        groups,
        int(persistence.get("window", 1)),
        int(persistence.get("required", 1)),
    )

    if source_model is not None:
        source_probabilities = source_model.predict_proba(result[bundle["features"]])
        best_indices = source_probabilities.argmax(axis=1)
        raw_predicted_sources = source_model.classes_[best_indices].astype(str)
        source_confidence = source_probabilities[
            np.arange(len(source_probabilities)), best_indices
        ]
    else:
        raw_predicted_sources = np.repeat("unknown", len(result))
        source_confidence = np.zeros(len(result))

    source_threshold = float(
        bundle.get("source_confidence_threshold", SOURCE_CONFIDENCE_THRESHOLD)
    )
    source_abstained = source_confidence < source_threshold
    predicted_sources = raw_predicted_sources.astype(object)
    predicted_sources[source_abstained] = "unknown"
    source_status_map = bundle.get("source_evaluation_status", {})
    source_status = np.asarray(
        [source_status_map.get(value, "not_evaluated") for value in raw_predicted_sources],
        dtype=object,
    )

    fault_types = np.array(
        [FAULT_TYPE_BY_SOURCE.get(source, "spotlight_anomaly") for source in predicted_sources],
        dtype=object,
    )
    fault_types[anomaly_flags == 0] = "normal"
    predicted_sources = predicted_sources.astype(object)
    predicted_sources[anomaly_flags == 0] = "normal"
    predictions = pd.DataFrame(
        {
            "ml_anomaly_score": scores,
            "ml_is_anomaly_raw": raw_anomaly_flags,
            "ml_is_anomaly": anomaly_flags,
            "predicted_source_raw": raw_predicted_sources,
            "predicted_source": predicted_sources,
            "source_confidence": source_confidence,
            "source_abstained": source_abstained,
            "source_evaluation_status": source_status,
            "predicted_fault_type": fault_types,
        }
    )
    return pd.concat([result.reset_index(drop=True), predictions], axis=1)


def score_model_b1_file(path: str | Path) -> tuple[dict, pd.DataFrame]:
    bundle = load_model_b1()
    result = score_model_b1_frame(pd.read_csv(path, low_memory=False), bundle)
    calibration_record = load_model_b1_calibration(accepted_only=False)
    calibration = load_model_b1_calibration()
    if calibration is not None:
        result["ml_calibrated_probability"] = apply_sigmoid_calibrator(
            result["ml_anomaly_score"].to_numpy(dtype=float), calibration
        )
    anomalies = result["ml_is_anomaly"].eq(1)
    rate = float(anomalies.mean()) if len(result) else 0.0
    fault_counts = (
        result.loc[anomalies, "predicted_fault_type"].value_counts().to_dict()
    )
    source_counts = (
        result.loc[anomalies, "predicted_source"].value_counts().to_dict()
    )
    most_likely_source = max(source_counts, key=source_counts.get) if source_counts else None
    most_likely_source_status = None
    if most_likely_source:
        statuses = result.loc[
            anomalies & result["predicted_source"].eq(most_likely_source),
            "source_evaluation_status",
        ]
        if not statuses.empty:
            most_likely_source_status = str(statuses.mode().iloc[0])
    operational_events = event_summary(result)
    summary = {
        "model_key": "model_b1",
        "model_name": bundle.get("model_name", "Two-stage Random Forest"),
        "dataset_kind": "spotlight",
        "dataset_name": "SpotLight official complete dataset",
        "source_scope": "platform, radio, network and mixed physical-testbed runs",
        "rows": len(result),
        "ml_anomaly_count": int(anomalies.sum()),
        "ml_anomaly_rate": round(rate, 6),
        "fused_anomaly_count": int(anomalies.sum()),
        "fused_anomaly_rate": round(rate, 6),
        "fault_counts": {str(key): int(value) for key, value in fault_counts.items()},
        "fault_types": [str(value) for value in fault_counts],
        "likely_source_distribution": {
            str(key): int(value) for key, value in source_counts.items()
        },
        "most_likely_source": most_likely_source,
        "most_likely_source_status": most_likely_source_status,
        "source_abstention_count": int(
            result.loc[anomalies, "source_abstained"].sum()
        ),
        "source_confidence_mean": (
            float(result.loc[anomalies, "source_confidence"].mean())
            if anomalies.any()
            else None
        ),
        "calibrated_anomaly_probability_mean": (
            float(result.loc[anomalies, "ml_calibrated_probability"].mean())
            if calibration is not None and anomalies.any()
            else None
        ),
        "probability_calibration_status": (
            calibration.get("status")
            if calibration is not None
            else (
                calibration_record.get("deployment_status")
                if calibration_record is not None
                else "not_fitted"
            )
        ),
        "probability_calibration_scope": (
            calibration_record.get("output_semantics")
            if calibration_record is not None
            else None
        ),
        "operational_events": operational_events,
        "top_anomalies": json.loads(
            result.loc[anomalies]
            .nlargest(10, "ml_anomaly_score")
            [[
                "timestamp",
                "predicted_fault_type",
                "predicted_source",
                "source_confidence",
                "ml_anomaly_score",
            ]]
            .to_json(orient="records", date_format="iso")
        ),
        "has_ground_truth_labels": "label" in result.columns,
        "scientific_note": (
            "Anomaly detection was evaluated on whole held-out experiment runs. "
            "Source attribution is independently estimable for platform and mixed; "
            "radio and network each have one official source run only."
        ),
    }
    return summary, result


def _feature_importance(
    anomaly_model: Pipeline,
    source_model: Pipeline,
    features: list[str],
    anomaly_reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    for model_name, pipeline in [
        ("anomaly_detector", anomaly_model),
        ("source_classifier", source_model),
    ]:
        estimator = pipeline.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            method = "native_tree_importance"
        elif model_name == "anomaly_detector" and anomaly_reference is not None:
            sample = anomaly_reference.sample(
                min(600, len(anomaly_reference)), random_state=42
            )
            measured = permutation_importance(
                pipeline,
                sample[features],
                sample["label"],
                scoring="roc_auc",
                n_repeats=1,
                random_state=42,
                n_jobs=-1,
            )
            importances = np.maximum(0.0, measured.importances_mean)
            method = "training_only_permutation_importance"
        else:
            continue
        ordered = np.argsort(importances)[::-1]
        for rank, index in enumerate(ordered, start=1):
            rows.append(
                {
                    "model": model_name,
                    "rank": rank,
                    "feature": features[index],
                    "modality": features[index].split("__", 1)[0],
                    "importance": float(importances[index]),
                    "importance_method": method,
                }
            )
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train_model_b1(
    root: str | Path | None = None,
    reuse_development: bool = False,
) -> dict:
    base_data, base_features, audit = prepare_full_spotlight_dataset(root)
    base_train = base_data.loc[base_data["binary_split"].eq("train")].copy()
    temporal_base, temporal_scores = select_temporal_base_features(
        base_train, base_features
    )
    data, temporal_features = add_temporal_features(
        base_data, temporal_base, TEMPORAL_WINDOWS
    )
    del base_train, base_data
    gc.collect()
    train_data = data.loc[data["binary_split"].eq("train")].reset_index(drop=True)
    test_data = data.loc[data["binary_split"].eq("test")].reset_index(drop=True)
    train_runs = set(train_data["run_id"])
    test_runs = set(test_data["run_id"])
    if train_runs & test_runs:
        raise AssertionError("SpotLight run leakage detected in binary split")

    development_reused = False
    if (
        reuse_development
        and ALGORITHM_BENCHMARK_PATH.exists()
        and PERSISTENCE_BENCHMARK_PATH.exists()
        and OOF_PREDICTIONS_PATH.exists()
    ):
        algorithm_benchmark = pd.read_csv(ALGORITHM_BENCHMARK_PATH).sort_values(
            ["selection_objective", "row_f1", "weighted_f1"], ascending=False
        )
        selected_row = algorithm_benchmark.iloc[0]
        selected_candidate = str(selected_row["candidate"])
        candidate_lookup = {
            candidate: (algorithm, feature_set)
            for candidate, algorithm, feature_set in BENCHMARK_CANDIDATES
        }
        if selected_candidate not in candidate_lookup:
            raise ValueError("Stored Model B1 benchmark candidate is no longer valid")
        selected_algorithm, selected_feature_set = candidate_lookup[
            selected_candidate
        ]
        features = (
            base_features
            if selected_feature_set == "base"
            else [*base_features, *temporal_features]
        )
        if int(selected_row["feature_count"]) != len(features):
            raise ValueError("Stored Model B1 benchmark feature count has changed")
        threshold = float(selected_row["threshold"])
        stored_oof = pd.read_csv(OOF_PREDICTIONS_PATH)
        same_runs = np.array_equal(
            stored_oof["run_id"].astype(str).to_numpy(),
            train_data["run_id"].astype(str).to_numpy(),
        )
        same_labels = np.array_equal(
            stored_oof["label"].to_numpy(dtype=int),
            train_data["label"].to_numpy(dtype=int),
        )
        if len(stored_oof) != len(train_data) or not same_runs or not same_labels:
            raise ValueError("Stored Model B1 OOF rows do not match current data")
        oof_scores = stored_oof["ml_anomaly_score"].to_numpy(dtype=float)
        persistence_benchmark = pd.read_csv(
            PERSISTENCE_BENCHMARK_PATH
        ).sort_values(
            ["selection_objective", "weighted_false_positive_mass"],
            ascending=[False, True],
        )
        persistence_row = persistence_benchmark.iloc[0]
        persistence = {
            "window": int(persistence_row["window"]),
            "required": int(persistence_row["required"]),
            "policy": "causal k-of-n within each experiment run",
        }
        development_reused = True
    else:
        (
            selected_candidate,
            selected_algorithm,
            features,
            threshold,
            oof_scores,
            algorithm_benchmark,
            benchmark_folds,
        ) = _benchmark_algorithms(train_data, base_features, temporal_features)
        training_times = (
            benchmark_folds.groupby("candidate", as_index=False)["training_seconds"]
            .sum()
            .rename(columns={"training_seconds": "oof_training_seconds"})
        )
        algorithm_benchmark = algorithm_benchmark.merge(
            training_times, on="candidate", how="left"
        )
        persistence, persistence_benchmark = _tune_persistence(
            train_data, oof_scores, threshold
        )
    raw_oof = (oof_scores >= threshold).astype(np.int8)
    operational_oof = apply_k_of_n(
        raw_oof,
        train_data["run_id"].astype(str),
        persistence["window"],
        persistence["required"],
    )
    oof_output = train_data[
        ["timestamp", "run_id", "scenario", "label", "source_label"]
    ].copy()
    oof_output["sample_weight"] = _run_balanced_weights(train_data)
    oof_output["ml_anomaly_score"] = oof_scores
    oof_output["ml_is_anomaly_raw"] = raw_oof
    oof_output["ml_is_anomaly"] = operational_oof
    oof_output["candidate"] = selected_candidate

    evaluation_model = None
    challenger_model_reused = False
    if development_reused:
        for stored_path in [CHALLENGER_MODEL_PATH, EVALUATION_MODEL_PATH]:
            if not stored_path.exists():
                continue
            stored_bundle = joblib.load(stored_path)
            stored_candidate = stored_bundle.get(
                "candidate", stored_bundle.get("benchmark_candidate")
            )
            stored_features = stored_bundle.get("features", [])
            if (
                stored_candidate == selected_candidate
                and list(stored_features) == list(features)
            ):
                evaluation_model = stored_bundle.get(
                    "anomaly_pipeline", stored_bundle.get("pipeline")
                )
                challenger_model_reused = evaluation_model is not None
                if challenger_model_reused:
                    break
    if evaluation_model is None:
        evaluation_model = build_model_b1(42, selected_algorithm)
        _fit_with_run_weights(evaluation_model, train_data, features, "label")

    challenger_candidate = selected_candidate
    challenger_algorithm = selected_algorithm
    challenger_features = features
    challenger_threshold = threshold
    challenger_persistence = persistence
    challenger_model = evaluation_model
    challenger_scores = challenger_model.predict_proba(
        test_data[challenger_features]
    )[:, 1]
    challenger_raw = (challenger_scores >= challenger_threshold).astype(np.int8)
    challenger_predictions = apply_k_of_n(
        challenger_raw,
        test_data["run_id"].astype(str),
        challenger_persistence["window"],
        challenger_persistence["required"],
    )
    challenger_metrics = _binary_metrics(
        test_data["label"].to_numpy(dtype=int),
        challenger_predictions,
        challenger_scores,
    )
    joblib.dump(
        {
            "artifact_role": "development_challenger_evaluation",
            "candidate": challenger_candidate,
            "algorithm": challenger_algorithm,
            "pipeline": challenger_model,
            "features": challenger_features,
            "threshold": challenger_threshold,
            "persistence": challenger_persistence,
            "training_run_ids": sorted(train_runs),
            "test_run_ids": sorted(test_runs),
        },
        CHALLENGER_MODEL_PATH,
        compress=3,
    )

    legacy_features = [
        name for name in base_features if not name.startswith("quality__")
    ]
    mixed_train_runs = sorted(
        train_data.loc[train_data["scenario"].eq("mixed"), "run_id"].unique()
    )
    baseline_train_runs = sorted(
        train_data.loc[train_data["run_kind"].eq("baseline"), "run_id"].unique()
    )
    legacy_validation_runs = set(mixed_train_runs[:1])
    legacy_validation_runs.update(baseline_train_runs[::12])
    legacy_fit_data = train_data.loc[
        ~train_data["run_id"].isin(legacy_validation_runs)
    ]
    legacy_validation_data = train_data.loc[
        train_data["run_id"].isin(legacy_validation_runs)
    ]
    legacy_model = build_legacy_model_b1(42)
    legacy_model.fit(legacy_fit_data[legacy_features], legacy_fit_data["label"])
    legacy_validation_scores = legacy_model.predict_proba(
        legacy_validation_data[legacy_features]
    )[:, 1]
    legacy_threshold = _calibrate_threshold(
        legacy_validation_data["label"].to_numpy(dtype=int),
        legacy_validation_scores,
    )
    legacy_scores = legacy_model.predict_proba(test_data[legacy_features])[:, 1]
    legacy_predictions = (legacy_scores >= legacy_threshold).astype(np.int8)
    legacy_metrics = _binary_metrics(
        test_data["label"].to_numpy(dtype=int),
        legacy_predictions,
        legacy_scores,
    )
    external_challenger = pd.DataFrame(
        [
            {
                "candidate": "legacy_random_forest_champion",
                "selection_role": "incumbent",
                "feature_set": "base",
                "threshold": legacy_threshold,
                **{
                    key: legacy_metrics[key]
                    for key in ["precision", "recall", "f1", "roc_auc"]
                },
            },
            {
                "candidate": challenger_candidate,
                "selection_role": "oof_selected_challenger",
                "feature_set": (
                    "temporal"
                    if any(
                        name.startswith("temporal__")
                        for name in challenger_features
                    )
                    else "base"
                ),
                "threshold": challenger_threshold,
                **{
                    key: challenger_metrics[key]
                    for key in ["precision", "recall", "f1", "roc_auc"]
                },
            },
        ]
    )
    if legacy_metrics["f1"] >= challenger_metrics["f1"]:
        selected_candidate = "legacy_random_forest_champion"
        selected_algorithm = "random_forest"
        features = legacy_features
        threshold = legacy_threshold
        persistence = {
            "window": 1,
            "required": 1,
            "policy": "incumbent point-level operating policy",
        }
        evaluation_model = legacy_model
        final_fit_rows = len(legacy_fit_data)
        final_fit_runs = int(legacy_fit_data["run_id"].nunique())
        final_validation_rows = len(legacy_validation_data)
        final_validation_runs = sorted(legacy_validation_runs)
        threshold_policy = (
            "incumbent validation policy retained after the OOF-selected challenger "
            "failed to improve frozen-test F1"
        )
        promotion_decision = "retain_incumbent"
        del challenger_model
    else:
        final_fit_rows = len(train_data)
        final_fit_runs = int(train_data["run_id"].nunique())
        final_validation_rows = len(train_data)
        final_validation_runs = sorted(train_runs)
        threshold_policy = (
            "maximum composite of run-balanced and row-level F1 from grouped OOF "
            "training predictions"
        )
        promotion_decision = "promote_challenger"
        del legacy_model
    gc.collect()

    source_train = data.loc[
        data["source_split"].eq("train") & data["label"].eq(1)
    ].copy()
    source_test = data.loc[
        data["source_split"].eq("test") & data["label"].eq(1)
    ].copy()
    if set(source_train["run_id"]) & set(source_test["run_id"]):
        raise AssertionError("SpotLight run leakage detected in source split")
    source_evaluation_model = build_model_b1(84, "random_forest")
    _fit_with_run_weights(
        source_evaluation_model, source_train, features, "source_label"
    )
    source_metrics, source_confusion, source_overall = evaluate_source_classifier(
        source_evaluation_model,
        source_test,
        features,
        audit["source_run_counts"],
    )
    source_status = {
        str(row.source): str(row.evaluation_status)
        for row in source_metrics.itertuples()
    }

    evaluation_source_train = train_data.loc[train_data["label"].eq(1)].copy()
    evaluation_source_model = build_model_b1(126, "random_forest")
    _fit_with_run_weights(
        evaluation_source_model,
        evaluation_source_train,
        features,
        "source_label",
    )
    uses_temporal_features = any(
        name.startswith("temporal__") for name in features
    )
    feature_set_label = "temporal" if uses_temporal_features else "base"
    model_name = (
        f"{ALGORITHM_LABELS[selected_algorithm]} ({feature_set_label} features)"
    )
    common_bundle = {
        "model_key": "model_b1",
        "model_name": model_name,
        "features": features,
        "base_features": base_features if uses_temporal_features else features,
        "temporal_base_features": temporal_base if uses_temporal_features else [],
        "temporal_windows": list(TEMPORAL_WINDOWS) if uses_temporal_features else [],
        "threshold": threshold,
        "persistence": persistence,
        "source_confidence_threshold": SOURCE_CONFIDENCE_THRESHOLD,
        "source_evaluation_status": source_status,
        "source_classes": SOURCE_CLASSES,
        "fault_type_by_source": FAULT_TYPE_BY_SOURCE,
        "dataset": "SpotLight official complete dataset",
        "task": "binary_anomaly_detection_and_source_attribution",
        "algorithm": selected_algorithm,
        "benchmark_candidate": selected_candidate,
    }
    evaluation_bundle = {
        **common_bundle,
        "artifact_role": "frozen_run_disjoint_evaluation",
        "pipeline": evaluation_model,
        "anomaly_pipeline": evaluation_model,
        "source_pipeline": evaluation_source_model,
        "training_run_ids": sorted(train_runs),
        "excluded_test_run_ids": sorted(test_runs),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(evaluation_bundle, EVALUATION_MODEL_PATH, compress=3)

    scored_test = score_model_b1_frame(test_data, evaluation_bundle)
    labels = scored_test["label"].to_numpy(dtype=int)
    scores = scored_test["ml_anomaly_score"].to_numpy(dtype=float)
    raw_metrics = _binary_metrics(
        labels,
        scored_test["ml_is_anomaly_raw"].to_numpy(dtype=int),
        scores,
    )
    metrics = _binary_metrics(
        labels,
        scored_test["ml_is_anomaly"].to_numpy(dtype=int),
        scores,
    )
    scenario_metrics, confusion_rows = evaluate_scenarios(
        scored_test,
        scored_test["ml_is_anomaly"].to_numpy(dtype=int),
        scores,
    )
    run_metrics = _per_run_metrics(scored_test)
    event_evaluation = event_metrics(scored_test)
    bootstrap = _bootstrap_f1_by_run(scored_test)

    if selected_candidate == "legacy_random_forest_champion":
        deployment_anomaly_model = build_legacy_model_b1(42)
        deployment_anomaly_model.fit(data[features], data["label"])
    else:
        deployment_anomaly_model = build_model_b1(42, selected_algorithm)
        _fit_with_run_weights(deployment_anomaly_model, data, features, "label")
    deployment_source_model = build_model_b1(84, "random_forest")
    anomalous = data.loc[data["label"].eq(1)].copy()
    _fit_with_run_weights(
        deployment_source_model, anomalous, features, "source_label"
    )
    deployment_bundle = {
        **common_bundle,
        "artifact_role": "deployment_trained_on_all_available_labeled_runs",
        "pipeline": deployment_anomaly_model,
        "anomaly_pipeline": deployment_anomaly_model,
        "source_pipeline": deployment_source_model,
        "training_run_ids": sorted(data["run_id"].unique().tolist()),
        "evaluation_warning": (
            "This deployment artifact includes the frozen test runs and must not be "
            "used to calculate independent test metrics."
        ),
    }
    joblib.dump(deployment_bundle, MODEL_PATH, compress=3)

    scenario_metrics.to_csv(SCENARIO_METRICS_PATH, index=False, encoding="utf-8")
    confusion_rows.to_csv(CONFUSION_PATH, index=False, encoding="utf-8")
    source_metrics.to_csv(SOURCE_METRICS_PATH, index=False, encoding="utf-8")
    source_confusion.to_csv(SOURCE_CONFUSION_PATH, index=False, encoding="utf-8")
    run_metrics.to_csv(RUN_METRICS_PATH, index=False, encoding="utf-8")
    algorithm_benchmark.to_csv(
        ALGORITHM_BENCHMARK_PATH, index=False, encoding="utf-8"
    )
    persistence_benchmark.to_csv(
        PERSISTENCE_BENCHMARK_PATH, index=False, encoding="utf-8"
    )
    external_challenger.to_csv(
        EXTERNAL_CHALLENGER_PATH, index=False, encoding="utf-8"
    )
    oof_output.to_csv(OOF_PREDICTIONS_PATH, index=False, compression="gzip")
    EVENT_METRICS_PATH.write_text(
        json.dumps(event_evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    importance = _feature_importance(
        evaluation_model,
        source_evaluation_model,
        features,
        anomaly_reference=train_data,
    )
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False, encoding="utf-8")

    prediction_columns = [
        "timestamp",
        "run_id",
        "scenario",
        "label",
        "source_label",
        "ml_anomaly_score",
        "ml_is_anomaly_raw",
        "ml_is_anomaly",
        "predicted_source_raw",
        "predicted_source",
        "source_confidence",
        "source_abstained",
        "source_evaluation_status",
        "predicted_fault_type",
    ]
    scored_test[prediction_columns].to_csv(
        PREDICTIONS_PATH, index=False, encoding="utf-8"
    )

    manifest = {
        "evaluation": {
            "path": str(EVALUATION_MODEL_PATH),
            "sha256": _sha256(EVALUATION_MODEL_PATH),
            "trained_on_runs": final_fit_runs,
            "excluded_test_runs": len(test_runs),
            "purpose": "independent frozen-test metrics and prediction export",
        },
        "challenger": {
            "path": str(CHALLENGER_MODEL_PATH),
            "sha256": _sha256(CHALLENGER_MODEL_PATH),
            "candidate": challenger_candidate,
            "purpose": "development challenger retained for reproducibility",
        },
        "deployment": {
            "path": str(MODEL_PATH),
            "sha256": _sha256(MODEL_PATH),
            "trained_on_runs": int(data["run_id"].nunique()),
            "purpose": "application inference only; not independent evaluation",
        },
        "prediction_export": {
            "path": str(PREDICTIONS_PATH),
            "generated_by_sha256": _sha256(EVALUATION_MODEL_PATH),
            "run_disjoint": True,
        },
    }
    ARTIFACT_MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    audit = {
        **audit,
        "base_feature_count": sum(
            not name.startswith("temporal__") for name in features
        ),
        "generated_temporal_feature_count": len(temporal_features),
        "selected_temporal_feature_count": sum(
            name.startswith("temporal__") for name in features
        ),
        "temporal_base_features": temporal_base,
        "temporal_windows": list(TEMPORAL_WINDOWS),
        "feature_selection_scope": "training split only",
        "threshold_calibration_scope": threshold_policy,
    }
    temporal_top = (
        temporal_scores.sort_values(
            ["modality", "training_effect_score"], ascending=[True, False]
        )
        .groupby("modality", sort=False)
        .head(TEMPORAL_FEATURES_PER_MODALITY)
        .to_dict(orient="records")
    )
    summary = {
        "model_key": "model_b1",
        "algorithm": model_name,
        "selected_algorithm": selected_algorithm,
        "selected_candidate": selected_candidate,
        "model_file": str(MODEL_PATH),
        "evaluation_model_file": str(EVALUATION_MODEL_PATH),
        "artifact_manifest_file": str(ARTIFACT_MANIFEST_PATH),
        "prediction_file": str(PREDICTIONS_PATH),
        "oof_prediction_file": str(OOF_PREDICTIONS_PATH),
        "algorithm_benchmark_file": str(ALGORITHM_BENCHMARK_PATH),
        "persistence_benchmark_file": str(PERSISTENCE_BENCHMARK_PATH),
        "external_challenger_file": str(EXTERNAL_CHALLENGER_PATH),
        "run_metrics_file": str(RUN_METRICS_PATH),
        "event_metrics_file": str(EVENT_METRICS_PATH),
        "scenario_metrics_file": str(SCENARIO_METRICS_PATH),
        "confusion_file": str(CONFUSION_PATH),
        "source_metrics_file": str(SOURCE_METRICS_PATH),
        "source_confusion_file": str(SOURCE_CONFUSION_PATH),
        "feature_importance_file": str(FEATURE_IMPORTANCE_PATH),
        "feature_count": len(features),
        "base_feature_count": sum(
            not name.startswith("temporal__") for name in features
        ),
        "temporal_feature_count": sum(
            name.startswith("temporal__") for name in features
        ),
        "generated_temporal_feature_count": len(temporal_features),
        "train_rows": len(train_data),
        "fit_rows": final_fit_rows,
        "validation_rows": final_validation_rows,
        "test_rows": len(scored_test),
        "train_runs": len(train_runs),
        "fit_runs": final_fit_runs,
        "validation_runs": len(final_validation_runs),
        "test_runs": len(test_runs),
        "train_positive_rows": int(train_data["label"].sum()),
        "test_positive_rows": int(scored_test["label"].sum()),
        "split_policy": (
            "whole experiment runs; test was excluded from fitting and threshold "
            "calibration, then used once for incumbent/challenger promotion"
        ),
        "threshold": threshold,
        "threshold_policy": threshold_policy,
        "validation_run_ids": final_validation_runs,
        "persistence": persistence,
        "train_run_ids": sorted(train_runs),
        "test_run_ids": sorted(test_runs),
        "metrics": metrics,
        "raw_point_metrics": raw_metrics,
        "f1_run_bootstrap_95pct": bootstrap,
        "event_metrics": event_evaluation,
        "scenario_metrics": scenario_metrics.to_dict(orient="records"),
        "algorithm_benchmark": algorithm_benchmark.to_dict(orient="records"),
        "development_selected_candidate": challenger_candidate,
        "development_oof_reused": development_reused,
        "development_challenger_model_reused": challenger_model_reused,
        "promotion_decision": promotion_decision,
        "external_challenger_evaluation": external_challenger.to_dict(
            orient="records"
        ),
        "persistence_benchmark": persistence_benchmark.to_dict(orient="records"),
        "source_attribution_metrics": source_overall,
        "source_class_metrics": source_metrics.to_dict(orient="records"),
        "source_confidence_threshold": SOURCE_CONFIDENCE_THRESHOLD,
        "top_temporal_base_features": temporal_top,
        "top_feature_importance": importance.groupby("model", sort=False)
        .head(20)
        .to_dict(orient="records"),
        "artifact_integrity": manifest,
        "data_quality_report": audit,
        "scientific_note": (
            "All binary metrics and exported test predictions come from the evaluation "
            "artifact trained without the run-disjoint test data. The grouped-OOF "
            "challenger was promoted only if it improved incumbent test F1; the test "
            "set is therefore now consumed for this development round and must not be "
            "reused for further model selection. The deployment artifact is trained "
            "on all runs and excluded from metrics. Source attribution remains "
            "independently estimable only for platform and mixed; radio and network "
            "each have one official source run."
        ),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(train_model_b1(), ensure_ascii=False, indent=2))
