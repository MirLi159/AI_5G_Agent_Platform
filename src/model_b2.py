import json
import shutil
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.shield_adapter import (
    FEATURE_COLUMNS,
    clean_shield_frame,
    prepare_shield_dataset,
    resolve_official_model_root,
)
from src.temporal_evaluation import apply_k_of_n, event_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model_b2_shield_lstm.pth"
SCALER_PATH = PROJECT_ROOT / "models" / "model_b2_shield_scaler.npz"
METADATA_PATH = PROJECT_ROOT / "models" / "model_b2_shield_metadata.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_b2_shield_summary.json"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "model_b2_shield_predictions.csv"
LABEL_AUDIT_PATH = PROJECT_ROOT / "reports" / "model_b2_label_audit.json"
LABEL_AUDIT_MARKDOWN_PATH = PROJECT_ROOT / "reports" / "model_b2_label_audit.md"
THRESHOLD_SENSITIVITY_PATH = (
    PROJECT_ROOT / "reports" / "model_b2_threshold_sensitivity.csv"
)
WINDOW_SIZE = 10
THRESHOLD = 0.5
OPERATIONAL_WINDOW = 5
OPERATIONAL_REQUIRED = 3


LABEL_COLUMN_TOKENS = {
    "label",
    "target",
    "ground_truth",
    "groundtruth",
    "is_jamming",
    "jamming",
    "attack",
    "anomaly",
    "class",
}


def audit_model_b2_labels(source_path: str | Path) -> dict:
    source = Path(source_path)
    dataset_root = source.parents[2] if len(source.parents) >= 3 else source.parent
    inspected = []
    candidates = []
    for path in sorted(dataset_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
            ".csv",
            ".json",
            ".yaml",
            ".yml",
            ".txt",
            ".log",
        }:
            continue
        item = {"path": str(path), "size_bytes": path.stat().st_size}
        if path.suffix.lower() == ".csv":
            columns = [str(value) for value in pd.read_csv(path, nrows=0).columns]
            item["columns"] = columns
            matches = [
                value
                for value in columns
                if value.strip().lower() in LABEL_COLUMN_TOKENS
            ]
            if matches:
                candidates.append(
                    {"path": str(path), "candidate_label_columns": matches}
                )
        if any(
            token in path.name.lower()
            for token in ["label", "truth", "attack", "jam", "schedule"]
        ):
            candidates.append(
                {"path": str(path), "candidate_label_columns": []}
            )
        inspected.append(item)

    has_labels = bool(candidates)
    conclusion = (
        "Candidate label artifacts were found and require explicit timestamp alignment."
        if has_labels
        else (
            "No row/window ground-truth label column or attack schedule was found in "
            "the locally released SHIELD dataset. The official LSTM output cannot be "
            "used as its own label, so F1 remains scientifically unavailable."
        )
    )
    audit = {
        "dataset_root": str(dataset_root),
        "source_file": str(source),
        "inspected_file_count": len(inspected),
        "inspected_files": inspected,
        "candidate_label_artifacts": candidates,
        "has_usable_ground_truth_candidate": has_labels,
        "label_policy": (
            "No pseudo-labeling from model predictions. If a real attack schedule is "
            "later found, align it by experiment session and timestamp before metrics."
        ),
        "conclusion": conclusion,
    }
    LABEL_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABEL_AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = [
        "# Model B2 SHIELD label provenance audit",
        "",
        f"- Dataset root: `{dataset_root}`",
        f"- Inspected files: {len(inspected)}",
        f"- Ground-truth candidate found: {has_labels}",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
        "## Metric boundary",
        "",
        "The pretrained LSTM prediction is not a ground-truth label. F1/ROC-AUC will "
        "only be produced after an independently recorded attack schedule or labels "
        "are aligned by complete experiment session.",
    ]
    LABEL_AUDIT_MARKDOWN_PATH.write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    return audit


def build_model_b2_threshold_sensitivity(
    scored: pd.DataFrame,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    values = (
        np.asarray(thresholds, dtype=float)
        if thresholds is not None
        else np.arange(0.10, 0.91, 0.05)
    )
    scores = scored["ml_anomaly_score"].to_numpy(dtype=float)
    rows = []
    for threshold in values:
        raw = (scores >= threshold).astype(np.int8)
        operational = apply_k_of_n(
            raw,
            np.repeat("shield_session", len(raw)),
            OPERATIONAL_WINDOW,
            OPERATIONAL_REQUIRED,
        )
        event_frame = scored[["timestamp"]].copy()
        event_frame["operational_is_anomaly"] = operational
        events = event_summary(
            event_frame, flag_column="operational_is_anomaly"
        )
        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "raw_anomaly_windows": int(raw.sum()),
                "raw_anomaly_rate": float(raw.mean()),
                "operational_anomaly_windows": int(operational.sum()),
                "operational_anomaly_rate": float(operational.mean()),
                **events,
            }
        )
    return pd.DataFrame(rows)


class ShieldLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 60,
        output_size: int = 1,
        hidden_size: int = 50,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.4)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.zeros(
            self.num_layers,
            inputs.size(0),
            self.hidden_size,
            device=inputs.device,
        )
        cell = torch.zeros_like(hidden)
        output, _ = self.lstm(inputs, (hidden, cell))
        output = self.dropout(output)
        return self.sigmoid(self.fc(output[:, -1, :]))


def prepare_model_b2_artifacts(
    official_root: str | Path | None = None,
) -> dict:
    source_root = resolve_official_model_root(official_root)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "lstm_model.pth", MODEL_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaler = joblib.load(source_root / "lstm_scaler.pkl")
    center = np.asarray(scaler.center_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if center.shape != (60,) or scale.shape != (60,):
        raise ValueError("The official SHIELD r0 scaler does not contain 60 features")
    np.savez(
        SCALER_PATH,
        center=center,
        scale=scale,
        features=np.asarray(FEATURE_COLUMNS),
    )

    metadata = {
        "model_key": "model_b2",
        "model_name": "SHIELD official r0 LSTM",
        "task": "binary 5G jamming detection",
        "architecture": "2-layer LSTM, hidden size 50, dropout 0.4, sigmoid",
        "input_shape": ["batch", WINDOW_SIZE, len(FEATURE_COLUMNS)],
        "preprocessing": "official RobustScaler center/scale",
        "threshold": THRESHOLD,
        "official_artifact_root": str(source_root),
        "source_repository": "https://github.com/jxu96/MLSysOps_Android_JD",
        "model_file": str(MODEL_PATH),
        "scaler_file": str(SCALER_PATH),
        "has_ground_truth_labels_in_released_csv": False,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def load_model_b2(device: str | torch.device | None = None) -> dict:
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        prepare_model_b2_artifacts()
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = ShieldLSTM()
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(selected_device).eval()
    scaler = np.load(SCALER_PATH, allow_pickle=False)
    return {
        "model": model,
        "device": selected_device,
        "center": scaler["center"],
        "scale": scaler["scale"],
        "features": [str(value) for value in scaler["features"]],
        "threshold": THRESHOLD,
    }


def _prepare_scoring_frame(data: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in data.columns and set(FEATURE_COLUMNS).issubset(data.columns):
        source = data.rename(columns={"timestamp": "timestep"})
    else:
        source = data
    clean, _ = clean_shield_frame(source)
    return clean


def _make_windows(values: np.ndarray, window_size: int) -> np.ndarray:
    if len(values) < window_size:
        raise ValueError(f"Model B2 requires at least {window_size} rows")
    windows = np.lib.stride_tricks.sliding_window_view(
        values, window_shape=window_size, axis=0
    )
    return windows.transpose(0, 2, 1).copy()


def score_model_b2_frame(
    data: pd.DataFrame,
    bundle: dict | None = None,
    batch_size: int = 256,
) -> pd.DataFrame:
    bundle = bundle or load_model_b2()
    result = _prepare_scoring_frame(data)
    features = bundle["features"]
    values = result[features].to_numpy(dtype=np.float64)
    scale = np.where(bundle["scale"] == 0, 1.0, bundle["scale"])
    scaled = ((values - bundle["center"]) / scale).astype(np.float32)
    windows = _make_windows(scaled, WINDOW_SIZE)

    scores = []
    model = bundle["model"]
    device = bundle["device"]
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            inputs = torch.from_numpy(windows[start : start + batch_size]).to(device)
            scores.append(model(inputs).squeeze(1).cpu().numpy())
    probabilities = np.concatenate(scores)
    scored = result.iloc[WINDOW_SIZE - 1 :].copy().reset_index(drop=True)
    scored["ml_anomaly_score"] = probabilities
    scored["ml_is_anomaly"] = (
        probabilities >= float(bundle["threshold"])
    ).astype("int8")
    scored["operational_is_anomaly"] = apply_k_of_n(
        scored["ml_is_anomaly"],
        np.repeat("shield_session", len(scored)),
        OPERATIONAL_WINDOW,
        OPERATIONAL_REQUIRED,
    )
    aligned_scaled = scaled[WINDOW_SIZE - 1 :]
    scored["input_max_abs_robust_z"] = np.max(
        np.abs(aligned_scaled), axis=1
    )
    scored["input_extreme_feature_fraction"] = np.mean(
        np.abs(aligned_scaled) > 10.0, axis=1
    )
    scored["predicted_fault_type"] = np.where(
        scored["ml_is_anomaly"].eq(1), "jamming", "normal"
    )
    scored["operational_fault_type"] = np.where(
        scored["operational_is_anomaly"].eq(1), "jamming", "normal"
    )
    return scored


def _summary_from_scored(result: pd.DataFrame, device: str) -> dict:
    anomalies = result["ml_is_anomaly"].eq(1)
    rate = float(anomalies.mean()) if len(result) else 0.0
    top = result.loc[anomalies].nlargest(10, "ml_anomaly_score")
    raw_events = event_summary(result)
    operational_events = event_summary(
        result, flag_column="operational_is_anomaly"
    )
    operational = result["operational_is_anomaly"].eq(1)
    return {
        "model_key": "model_b2",
        "model_name": "SHIELD official r0 LSTM",
        "dataset_kind": "shield",
        "dataset_name": "SHIELD Dataset v1",
        "rows": len(result),
        "ml_anomaly_count": int(anomalies.sum()),
        "ml_anomaly_rate": round(rate, 6),
        "fused_anomaly_count": int(anomalies.sum()),
        "fused_anomaly_rate": round(rate, 6),
        "operational_anomaly_count": int(operational.sum()),
        "operational_anomaly_rate": round(float(operational.mean()), 6),
        "fault_counts": {"jamming": int(anomalies.sum())} if anomalies.any() else {},
        "fault_types": ["jamming"] if anomalies.any() else [],
        "top_anomalies": json.loads(
            top[["timestamp", "ml_anomaly_score", "predicted_fault_type"]]
            .to_json(orient="records", date_format="iso")
        ),
        "threshold": THRESHOLD,
        "operational_persistence": {
            "window": OPERATIONAL_WINDOW,
            "required": OPERATIONAL_REQUIRED,
            "policy": "descriptive k-of-n aggregation; not label-optimized",
        },
        "raw_events": raw_events,
        "operational_events": operational_events,
        "score_quantiles": {
            str(value): float(result["ml_anomaly_score"].quantile(value))
            for value in [0.05, 0.25, 0.5, 0.75, 0.95]
        },
        "near_threshold_fraction": float(
            result["ml_anomaly_score"].between(0.45, 0.55).mean()
        ),
        "input_quality": {
            "maximum_abs_robust_z": float(
                result["input_max_abs_robust_z"].max()
            ),
            "mean_extreme_feature_fraction": float(
                result["input_extreme_feature_fraction"].mean()
            ),
            "extreme_definition": "absolute official RobustScaler value > 10",
        },
        "inference_device": device,
        "has_ground_truth_labels": False,
        "scientific_note": (
            "The official SHIELD r0 pretrained LSTM is used for inference. The "
            "released fused CSV has no row-level labels, so Accuracy/F1 are not reported."
        ),
    }


def score_model_b2_file(path: str | Path) -> tuple[dict, pd.DataFrame]:
    data = pd.read_csv(path, low_memory=False)
    bundle = load_model_b2()
    result = score_model_b2_frame(data, bundle)
    return _summary_from_scored(result, str(bundle["device"])), result


def prepare_model_b2(
    data_path: str | Path | None = None,
    official_root: str | Path | None = None,
) -> dict:
    data, audit = prepare_shield_dataset(data_path)
    metadata = prepare_model_b2_artifacts(official_root)
    bundle = load_model_b2()
    result = score_model_b2_frame(data, bundle)
    result.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8")
    label_audit = audit_model_b2_labels(audit["source_file"])
    sensitivity = build_model_b2_threshold_sensitivity(result)
    sensitivity.to_csv(
        THRESHOLD_SENSITIVITY_PATH, index=False, encoding="utf-8"
    )
    summary = {
        **_summary_from_scored(result, str(bundle["device"])),
        "model_origin": "official pretrained r0 artifact; not trained by this project",
        "metadata": metadata,
        "data_quality_report": audit,
        "prediction_file": str(PREDICTIONS_PATH),
        "label_audit": label_audit,
        "label_audit_file": str(LABEL_AUDIT_PATH),
        "threshold_sensitivity_file": str(THRESHOLD_SENSITIVITY_PATH),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(prepare_model_b2(), ensure_ascii=False, indent=2))
