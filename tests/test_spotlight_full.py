from pathlib import Path

import numpy as np
import pandas as pd

from src.model_b1 import (
    _calibrate_composite_threshold,
    _run_folds,
    _run_balanced_weights,
    add_temporal_features,
    build_model_b1,
    evaluate_scenarios,
    score_model_b1_frame,
)
from src.spotlight_full_adapter import prepare_spotlight_run


def test_prepare_spotlight_run_merges_modalities_without_label_leakage(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "Anomaly" / "RADIO"
    run_root.mkdir(parents=True)
    timestamps = pd.date_range("2024-01-01", periods=4, freq="2s")
    pd.DataFrame(
        {
            "timestamp": timestamps,
            "Unnamed: 0": range(4),
            "cpu_mean": [1.0, 2.0, 3.0, 4.0],
            "anomaly": [0, 1, 1, 0],
        }
    ).to_csv(run_root / "platform.csv", index=False)
    pd.DataFrame(
        {
            "timestamp": [
                f"{value:%Y-%m-%d %H:%M:%S}.100000000" for value in timestamps
            ],
            "sinr_mean": [20.0, 10.0, 8.0, 19.0],
            "anomaly": [0, 1, 1, 0],
        }
    ).to_csv(run_root / "radio.csv", index=False)
    run = {
        "run_id": "anomaly/RADIO",
        "run_kind": "anomaly",
        "scenario": "radio",
        "platform_path": run_root / "platform.csv",
        "radio_path": run_root / "radio.csv",
    }

    prepared, audit = prepare_spotlight_run(run)

    assert prepared["label"].tolist() == [0, 1, 1, 0]
    assert prepared["source_label"].tolist() == ["normal", "radio", "radio", "normal"]
    assert "anomaly" not in prepared.columns
    assert "platform__cpu_mean" in prepared.columns
    assert "radio__sinr_mean" in prepared.columns
    assert prepared["quality__radio_matched"].eq(1.0).all()
    assert audit["radio_match_rate"] == 1.0


def test_scenario_metrics_include_each_held_out_source() -> None:
    scenarios = ["platform", "radio", "network", "mixed"]
    frame = pd.DataFrame(
        {
            "scenario": np.repeat(scenarios, 2),
            "label": np.tile([0, 1], 4),
        }
    )
    predictions = frame["label"].to_numpy()
    scores = np.tile([0.1, 0.9], 4)

    metrics, matrices = evaluate_scenarios(frame, predictions, scores)

    assert set(metrics["scenario"]) == {"overall", *scenarios}
    assert metrics["f1"].eq(1.0).all()
    assert metrics["roc_auc"].eq(1.0).all()
    assert len(matrices) == 5 * 4


def test_temporal_features_are_causal_and_stay_inside_run() -> None:
    frame = pd.DataFrame(
        {
            "run_id": ["a"] * 4 + ["b"] * 4,
            "timestamp": pd.date_range("2024-01-01", periods=8, freq="1s"),
            "platform__cpu": [1, 2, 3, 4, 100, 101, 102, 103],
        }
    )

    result, features = add_temporal_features(
        frame, ["platform__cpu"], windows=(2,)
    )

    assert "temporal__mean2__platform__cpu" in features
    run_b = result.loc[result["run_id"].eq("b")].reset_index(drop=True)
    assert np.isnan(run_b.loc[0, "temporal__delta1__platform__cpu"])
    assert run_b.loc[1, "temporal__mean2__platform__cpu"] == 100.5


def test_run_balanced_weights_equalize_binary_class_mass() -> None:
    frame = pd.DataFrame(
        {
            "run_id": ["normal"] * 8 + ["anomaly"] * 4,
            "label": [0] * 8 + [0, 0, 1, 1],
        }
    )

    weights = _run_balanced_weights(frame)

    assert np.isclose(weights[frame["label"].eq(0)].sum(), len(frame) / 2)
    assert np.isclose(weights[frame["label"].eq(1)].sum(), len(frame) / 2)


def test_run_folds_cover_each_run_once_and_keep_both_run_types() -> None:
    frame = pd.DataFrame(
        {
            "run_id": np.repeat([f"normal-{i}" for i in range(6)] + [f"fault-{i}" for i in range(3)], 2),
            "label": np.repeat([0] * 6 + [1] * 3, 2),
        }
    )

    folds = _run_folds(frame, n_splits=3)

    flattened = [run_id for fold in folds for run_id in fold]
    assert len(flattened) == len(set(flattened)) == 9
    for fold in folds:
        assert any(run_id.startswith("normal") for run_id in fold)
        assert any(run_id.startswith("fault") for run_id in fold)


def test_temporal_bundle_scores_raw_and_persistent_predictions() -> None:
    frame = pd.DataFrame(
        {
            "run_id": ["train"] * 12,
            "timestamp": pd.date_range("2024-01-01", periods=12, freq="1s"),
            "platform__cpu": np.arange(12, dtype=float),
            "label": [0] * 6 + [1] * 6,
            "scenario": ["platform"] * 12,
            "source_label": ["normal"] * 6 + ["platform"] * 6,
        }
    )
    prepared, derived = add_temporal_features(
        frame, ["platform__cpu"], windows=(2,)
    )
    features = ["platform__cpu", *derived]
    model = build_model_b1(algorithm="extra_trees", compact=True)
    model.fit(prepared[features], prepared["label"])
    bundle = {
        "features": features,
        "base_features": ["platform__cpu"],
        "temporal_base_features": ["platform__cpu"],
        "temporal_windows": [2],
        "anomaly_pipeline": model,
        "source_pipeline": None,
        "threshold": 0.5,
        "persistence": {"window": 3, "required": 2},
    }

    scored = score_model_b1_frame(frame, bundle)

    assert {"ml_is_anomaly_raw", "ml_is_anomaly"}.issubset(scored.columns)
    assert scored.loc[0, "predicted_source"] == "normal"


def test_composite_threshold_accounts_for_row_and_run_balanced_f1() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1], dtype=int)
    scores = np.array([0.05, 0.10, 0.40, 0.45, 0.50, 0.90])
    run_weights = np.array([0.2, 0.2, 0.2, 0.2, 2.0, 2.0])

    threshold, details = _calibrate_composite_threshold(
        labels, scores, run_weights
    )

    assert 0.4 < threshold <= 0.5
    assert details["selection_objective"] > 0
