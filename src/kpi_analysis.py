from pathlib import Path

import pandas as pd

from src.model_a import score_model_a_file, score_model_a_frame
from src.model_b1 import score_model_b1_file, score_model_b1_frame
from src.model_router import detect_model_from_file, detect_model_from_frame


def risk_level(score: float) -> str:
    if score >= 80:
        return "critical"
    if score >= 45:
        return "high"
    if score >= 20:
        return "medium"
    return "low"


def _add_risk(summary: dict) -> dict:
    anomaly_rate = float(summary.get("fused_anomaly_rate", 0.0))
    fault_types = set(summary.get("fault_types", []))
    boost = 0.0
    if "jamming" in fault_types:
        boost = 45.0
    elif any(value.startswith("spotlight_") for value in fault_types):
        boost = 20.0
    elif fault_types:
        boost = 15.0
    score = round(min(100.0, anomaly_rate * 100.0 + boost), 2)
    return {
        **summary,
        "risk_score": score,
        "risk_level": risk_level(score),
        "risk_policy": "anomaly-rate heuristic for triage; not a calibrated failure probability",
    }


def _frame_summary(model_key: str, result: pd.DataFrame) -> dict:
    anomalies = result["ml_is_anomaly"].eq(1)
    fault_counts = (
        result.loc[anomalies, "predicted_fault_type"].value_counts().to_dict()
    )
    rate = float(anomalies.mean()) if len(result) else 0.0
    model_names = {
        "model_a": "Isolation Forest",
        "model_b1": "Two-stage Random Forest",
        "model_b2": "SHIELD official r0 LSTM",
    }
    label_status = model_key == "model_b1" and "label" in result.columns
    return {
        "model_key": model_key,
        "model_name": model_names[model_key],
        "rows": len(result),
        "ml_anomaly_count": int(anomalies.sum()),
        "ml_anomaly_rate": round(rate, 6),
        "fused_anomaly_count": int(anomalies.sum()),
        "fused_anomaly_rate": round(rate, 6),
        "fault_counts": {str(key): int(value) for key, value in fault_counts.items()},
        "fault_types": [str(value) for value in fault_counts],
        "has_ground_truth_labels": label_status,
    }


def analyze_kpi_data(
    data: pd.DataFrame,
    model_key: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    selected = model_key or detect_model_from_frame(data)
    if selected == "model_a":
        result = score_model_a_frame(data)
    elif selected == "model_b1":
        result = score_model_b1_frame(data)
    elif selected == "model_b2":
        from src.model_b2 import score_model_b2_frame

        result = score_model_b2_frame(data)
    else:
        raise ValueError(f"Unknown KPI model: {selected}")
    return _add_risk(_frame_summary(selected, result)), result


def analyze_kpi_file(
    path: str | Path,
    model_key: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    selected = model_key or detect_model_from_file(path)
    if selected == "model_a":
        summary, result = score_model_a_file(path)
    elif selected == "model_b1":
        summary, result = score_model_b1_file(path)
    elif selected == "model_b2":
        from src.model_b2 import score_model_b2_file

        summary, result = score_model_b2_file(path)
    else:
        raise ValueError(f"Unknown KPI model: {selected}")
    return _add_risk(summary), result
