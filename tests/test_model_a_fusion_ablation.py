import numpy as np
import pandas as pd

from src.model_a_fusion_ablation import run_model_a_fusion_ablation


def test_model_a_fusion_ablation_is_complete_and_label_honest(tmp_path) -> None:
    rng = np.random.default_rng(7)
    rows = 600
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=rows, freq="15min"),
            "split": ["train"] * 300 + ["validation"] * 150 + ["test"] * 150,
        }
    )
    latent = rng.normal(size=rows)
    for index, model in enumerate(
        ("isolation_forest", "robust_zscore", "autoencoder")
    ):
        scores = latent + rng.normal(scale=0.7 + index * 0.1, size=rows)
        threshold = np.quantile(scores[:300], 0.90)
        frame[f"{model}_score"] = scores
        frame[f"{model}_is_anomaly"] = (scores >= threshold).astype(int)
    score_path = tmp_path / "scores.csv"
    frame.to_csv(score_path, index=False)

    summary = run_model_a_fusion_ablation(
        score_path,
        output_directory=tmp_path / "reports",
        baseline_metrics_path=tmp_path / "missing_metrics.csv",
        chunksize=113,
    )
    metrics = pd.read_csv(summary["outputs"]["metrics"])
    counts = metrics.set_index("method_key")["anomalies"]

    assert summary["method_count"] == 16
    assert summary["rows"] == rows
    assert summary["has_ground_truth_labels"] is False
    assert len(metrics.loc[metrics["family"].eq("percentile_score_fusion")]) == 4
    assert counts["vote_any_1_of_3"] >= counts["vote_majority_2_of_3"]
    assert counts["vote_majority_2_of_3"] >= counts["vote_unanimous_3_of_3"]
    assert not {"accuracy", "precision", "recall", "f1"}.intersection(metrics.columns)
    assert "train rows" in summary["threshold_scope"]
