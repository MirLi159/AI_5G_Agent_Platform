import json

import numpy as np
import pandas as pd

from src.live_pm_adapter import MODEL_FEATURES
from src.model_a_baselines import (
    autoencoder_scores,
    create_autoencoder_runtime,
    fit_robust_zscore,
    robust_zscore_scores,
    train_autoencoder,
)
from src.model_a_benchmark import (
    DAILY_PATH,
    MODEL_METRICS_PATH,
    OVERLAP_PATH,
    SUMMARY_PATH,
    evaluate_benchmark_reviews,
)


def _synthetic_kpi(rows: int = 400, seed: int = 7) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    values = random.normal(0, 1, size=(rows, len(MODEL_FEATURES))).astype(np.float32)
    return pd.DataFrame(values, columns=MODEL_FEATURES)


def test_robust_zscore_flags_extreme_multivariate_record(tmp_path) -> None:
    train = _synthetic_kpi()
    bundle, stats = fit_robust_zscore(train, tmp_path / "robust.joblib")
    normal_score = float(robust_zscore_scores(train.iloc[[0]], bundle)[0])
    extreme = train.iloc[[0]].copy()
    extreme.loc[:, MODEL_FEATURES[3]] = 100.0
    extreme_score = float(robust_zscore_scores(extreme, bundle)[0])
    assert stats["threshold"] > 0
    assert extreme_score > normal_score
    assert extreme_score > bundle["threshold"]


def test_autoencoder_trains_saves_and_scores_on_cpu(tmp_path) -> None:
    train = _synthetic_kpi(rows=240)
    bundle, stats = train_autoencoder(
        train,
        tmp_path / "autoencoder.pt",
        epochs=3,
        batch_size=64,
        patience=2,
        device="cpu",
    )
    runtime = create_autoencoder_runtime(bundle, device="cpu")
    scores = autoencoder_scores(train.iloc[:20], runtime, batch_size=8)
    assert len(scores) == 20
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert bundle["threshold"] > 0
    assert 1 <= bundle["best_epoch"] <= 3
    assert stats["device"] == "cpu"


def test_benchmark_label_metrics_stay_locked_without_reviews() -> None:
    metadata, metrics = evaluate_benchmark_reviews([])
    assert metadata["confirmed_rows"] == 0
    assert metadata["metrics_available"] is False
    assert metrics.empty


def test_generated_benchmark_reports_are_internally_consistent() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = pd.read_csv(MODEL_METRICS_PATH)
    overlap = pd.read_csv(OVERLAP_PATH)
    daily = pd.read_csv(DAILY_PATH)

    assert summary["rows"] == 2_213_361
    assert summary["training_rows"] == 100_000
    assert summary["has_ground_truth_labels"] is False
    assert set(metrics["model_key"]) == {
        "isolation_forest",
        "robust_zscore",
        "autoencoder",
    }
    assert metrics["threshold"].gt(0).all()
    assert metrics["train_anomaly_rate"].between(0.018, 0.022).all()
    assert len(overlap) == 6
    assert overlap["jaccard"].between(0, 1).all()

    daily_counts = daily.groupby("model_key", observed=True)["anomalies"].sum()
    reported_counts = metrics.set_index("model_key")["anomalies"]
    pd.testing.assert_series_equal(
        daily_counts.sort_index().astype(int),
        reported_counts.sort_index().astype(int),
        check_names=False,
    )
