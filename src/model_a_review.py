import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.database import DATABASE_PATH, list_model_a_reviews
from src.live_pm_adapter import KEY_COLUMNS, MODEL_FEATURES
from src.model_a import SCORES_PATH
from src.model_a_validation import (
    CANDIDATE_LABELS,
    DATA_QUALITY_PATH,
    REVIEW_QUEUE_PATH,
    hydrate_candidate_features,
)
from src.schemas import ModelAReview


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_QUEUE_PATH = REPORTS_DIR / "model_a_evaluation_review_queue.csv"
LABEL_EXPORT_PATH = REPORTS_DIR / "model_a_confirmed_labels.csv"
EVALUATION_SAMPLE_PER_STRATUM = 50
MIN_REVIEWS_PER_STRATUM = 20

DECISION_LABELS = {
    "confirmed_fault": "确认故障",
    "false_alarm": "确认误报",
    "uncertain": "暂不确定",
}
FAULT_TYPE_LABELS = {
    "weak_coverage": "弱覆盖",
    "interference": "无线干扰",
    "congestion": "网络拥塞",
    "energy_anomaly": "能耗异常",
    "equipment_or_platform": "设备或平台故障",
    "data_quality": "数据质量问题",
    "other": "其他",
}
LABEL_SOURCE_LABELS = {
    "alarm_record": "基站告警记录",
    "manual_inspection": "现场或远程人工检查",
    "maintenance_record": "维护或试验记录",
    "other_evidence": "其他可追溯证据",
}
QUEUE_LABELS = {
    "priority_candidate": "高优先级异常候选",
    "evaluation_sample": "分层随机评估样本",
    "external": "外部导入记录",
}


def make_candidate_id(base_station: Any, sector: Any, timestamp: Any) -> str:
    parsed_timestamp = pd.to_datetime(timestamp, errors="raise")
    sector_number = pd.to_numeric(pd.Series([sector]), errors="raise").iloc[0]
    sector_text = (
        str(int(sector_number))
        if float(sector_number).is_integer()
        else str(sector_number)
    )
    canonical = "|".join(
        [
            str(base_station).strip(),
            sector_text,
            parsed_timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
        ]
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16].upper()
    return f"MA-{digest}"


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def candidate_snapshot(candidate: pd.Series | dict[str, Any]) -> dict[str, Any]:
    values = candidate.to_dict() if isinstance(candidate, pd.Series) else candidate
    return {str(key): _json_value(value) for key, value in values.items()}


def prepare_queue_frame(frame: pd.DataFrame, queue_type: str) -> pd.DataFrame:
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["base_station", "sector", "timestamp"])
    prediction_source = (
        data["model_prediction"]
        if "model_prediction" in data.columns
        else data["ml_is_anomaly"]
    )
    data["model_prediction"] = pd.to_numeric(
        prediction_source, errors="raise"
    ).astype(int)
    if not data["model_prediction"].isin([0, 1]).all():
        raise ValueError("Review queue contains an invalid model prediction")
    if "model_score" not in data.columns:
        data["model_score"] = pd.to_numeric(
            data["ml_anomaly_score"], errors="raise"
        )
    else:
        data["model_score"] = pd.to_numeric(data["model_score"], errors="raise")
    data["queue_type"] = queue_type
    if "sampling_weight" not in data.columns:
        data["sampling_weight"] = 1.0
    if "candidate_type" not in data.columns:
        data["candidate_type"] = data["predicted_fault_type"].fillna(
            "unknown_anomaly"
        )
    if "candidate_label" not in data.columns:
        data["candidate_label"] = data["candidate_type"].map(CANDIDATE_LABELS)
    normal = data["model_prediction"].eq(0)
    data.loc[normal, "candidate_type"] = "normal_control"
    data.loc[normal, "candidate_label"] = "模型正常对照"
    if "explanation" not in data.columns:
        data["explanation"] = ""
    data.loc[normal & data["explanation"].eq(""), "explanation"] = (
        "模型未判为异常；该记录用于检查潜在漏检，不代表已经确认正常。"
    )
    data["candidate_id"] = [
        make_candidate_id(station, sector, timestamp)
        for station, sector, timestamp in zip(
            data["base_station"], data["sector"], data["timestamp"], strict=True
        )
    ]
    return data.reset_index(drop=True)


def load_review_queues(
    priority_path: str | Path = REVIEW_QUEUE_PATH,
    evaluation_path: str | Path = EVALUATION_QUEUE_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    priority = prepare_queue_frame(
        pd.read_csv(priority_path, low_memory=False), "priority_candidate"
    )
    evaluation_source = Path(evaluation_path)
    evaluation = (
        prepare_queue_frame(
            pd.read_csv(evaluation_source, low_memory=False), "evaluation_sample"
        )
        if evaluation_source.exists()
        else pd.DataFrame()
    )
    return priority, evaluation


def build_evaluation_queue(
    score_path: str | Path = SCORES_PATH,
    output_path: str | Path = EVALUATION_QUEUE_PATH,
    sample_per_stratum: int = EVALUATION_SAMPLE_PER_STRATUM,
    seed: int = 20260715,
    chunksize: int = 200_000,
    hydrate_features: bool = True,
) -> pd.DataFrame:
    if sample_per_stratum < 1:
        raise ValueError("sample_per_stratum must be positive")
    source = Path(score_path)
    if not source.exists():
        raise FileNotFoundError(f"Model A score file not found: {source}")

    columns = [
        *KEY_COLUMNS,
        "split",
        "ml_anomaly_score",
        "ml_is_anomaly",
        "predicted_fault_type",
    ]
    random = np.random.default_rng(seed)
    reservoirs = {0: pd.DataFrame(), 1: pd.DataFrame()}
    population_sizes = {0: 0, 1: 0}

    for chunk in pd.read_csv(source, usecols=columns, chunksize=chunksize):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=KEY_COLUMNS)
        for prediction in (0, 1):
            subset = chunk.loc[chunk["ml_is_anomaly"].eq(prediction)].copy()
            population_sizes[prediction] += len(subset)
            if subset.empty:
                continue
            subset["_sample_key"] = random.random(len(subset))
            reservoirs[prediction] = pd.concat(
                [reservoirs[prediction], subset], ignore_index=True
            ).nsmallest(sample_per_stratum, "_sample_key")

    samples = []
    for prediction in (0, 1):
        sample = reservoirs[prediction].copy()
        if sample.empty:
            raise ValueError(f"No records found for model prediction {prediction}")
        sample_size = len(sample)
        sample["sampling_stratum"] = (
            "predicted_normal" if prediction == 0 else "predicted_anomaly"
        )
        sample["population_stratum_size"] = population_sizes[prediction]
        sample["sample_size"] = sample_size
        sample["sampling_weight"] = population_sizes[prediction] / sample_size
        samples.append(sample)
    sampled = pd.concat(samples, ignore_index=True)

    if hydrate_features and DATA_QUALITY_PATH.exists():
        quality = json.loads(DATA_QUALITY_PATH.read_text(encoding="utf-8"))
        raw_source = Path(quality.get("source_file", ""))
        if raw_source.exists():
            sampled = hydrate_candidate_features(sampled, raw_source)

    sampled["candidate_type"] = sampled["predicted_fault_type"]
    sampled["candidate_label"] = sampled["candidate_type"].map(CANDIDATE_LABELS)
    normal = sampled["ml_is_anomaly"].eq(0)
    sampled.loc[normal, "candidate_type"] = "normal_control"
    sampled.loc[normal, "candidate_label"] = "模型正常对照"
    sampled["explanation"] = np.where(
        normal,
        "随机抽取的模型正常记录，用于检查潜在漏检。",
        "随机抽取的模型异常记录，用于估计误报与检出表现。",
    )
    sampled["review_status"] = "pending_external_validation"
    sampled["confirmed_label"] = pd.NA
    sampled["confirmed_fault_type"] = pd.NA
    sampled["label_source"] = pd.NA
    sampled["review_date"] = sampled["timestamp"].dt.date.astype(str)
    sampled = prepare_queue_frame(sampled, "evaluation_sample")
    sampled = sampled.sort_values("_sample_key").drop(columns="_sample_key")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(destination, index=False, encoding="utf-8")
    return sampled.reset_index(drop=True)


def review_from_candidate(
    candidate: pd.Series | dict[str, Any],
    *,
    review_decision: str,
    confirmed_fault_type: str | None,
    label_source: str,
    alarm_id: str | None,
    evidence_reference: str | None,
    review_notes: str | None,
    reviewer: str,
    reviewed_at: datetime | None = None,
) -> ModelAReview:
    row = candidate.to_dict() if isinstance(candidate, pd.Series) else dict(candidate)
    model_prediction = int(
        row["model_prediction"]
        if "model_prediction" in row
        else row["ml_is_anomaly"]
    )
    model_score = float(
        row["model_score"] if "model_score" in row else row["ml_anomaly_score"]
    )
    return ModelAReview(
        candidate_id=str(
            row.get("candidate_id")
            or make_candidate_id(row["base_station"], row["sector"], row["timestamp"])
        ),
        base_station=str(row["base_station"]),
        sector=str(row["sector"]),
        candidate_timestamp=pd.to_datetime(row["timestamp"], errors="raise").to_pydatetime(),
        model_prediction=model_prediction,
        model_score=model_score,
        candidate_type=str(row.get("candidate_type", "unknown_anomaly")),
        queue_type=str(row.get("queue_type", "external")),
        sampling_weight=float(row.get("sampling_weight", 1.0)),
        review_decision=review_decision,
        confirmed_fault_type=confirmed_fault_type,
        label_source=label_source,
        alarm_id=alarm_id or None,
        evidence_reference=evidence_reference or None,
        review_notes=review_notes or None,
        reviewer=reviewer,
        reviewed_at=reviewed_at or datetime.now().astimezone(),
        source_snapshot=candidate_snapshot(row),
    )


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= 0 else numerator / denominator


def compute_review_metrics(
    reviews: Iterable[dict[str, Any]],
    queue_type: str = "evaluation_sample",
    min_reviews_per_stratum: int = MIN_REVIEWS_PER_STRATUM,
) -> dict[str, Any]:
    selected = [row for row in reviews if row.get("queue_type") == queue_type]
    confirmed = [row for row in selected if row.get("ground_truth_label") in (0, 1)]
    raw = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    weighted = {"tp": 0.0, "fp": 0.0, "tn": 0.0, "fn": 0.0}
    reviewed_by_prediction = {0: 0, 1: 0}
    for row in confirmed:
        prediction = int(row["model_prediction"])
        reviewed_by_prediction[prediction] += 1

    population_by_prediction: dict[int, float] = {}
    for row in confirmed:
        prediction = int(row["model_prediction"])
        snapshot = row.get("source_snapshot") or {}
        population_size = snapshot.get("population_stratum_size")
        if population_size is not None:
            population_by_prediction[prediction] = float(population_size)

    for row in confirmed:
        prediction = int(row["model_prediction"])
        truth = int(row["ground_truth_label"])
        key = (
            "tp"
            if prediction == 1 and truth == 1
            else "fp"
            if prediction == 1
            else "fn"
            if truth == 1
            else "tn"
        )
        raw[key] += 1
        population_size = population_by_prediction.get(prediction)
        if population_size is not None:
            weight = population_size / reviewed_by_prediction[prediction]
        else:
            weight = float(row.get("sampling_weight") or 1.0)
        weighted[key] += weight

    precision = _safe_ratio(weighted["tp"], weighted["tp"] + weighted["fp"])
    recall = _safe_ratio(weighted["tp"], weighted["tp"] + weighted["fn"])
    f1 = (
        _safe_ratio(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    accuracy = _safe_ratio(
        weighted["tp"] + weighted["tn"], sum(weighted.values())
    )
    enough_strata = all(
        count >= min_reviews_per_stratum for count in reviewed_by_prediction.values()
    )
    metrics_available = enough_strata and all(
        value is not None for value in [precision, recall, f1, accuracy]
    )
    return {
        "queue_type": queue_type,
        "reviewed_total": len(selected),
        "confirmed_total": len(confirmed),
        "uncertain_total": len(selected) - len(confirmed),
        "reviewed_by_prediction": reviewed_by_prediction,
        "minimum_per_stratum": min_reviews_per_stratum,
        "metrics_available": metrics_available,
        "raw_confusion": raw,
        "weighted_confusion": {key: round(value, 3) for key, value in weighted.items()},
        "precision": precision if metrics_available else None,
        "recall": recall if metrics_available else None,
        "f1": f1 if metrics_available else None,
        "accuracy": accuracy if metrics_available else None,
        "scientific_note": (
            "指标仅使用分层随机评估样本，并按模型预测分层的总体数量加权。"
            "高优先级排障候选不参与指标计算；暂不确定记录也会被排除。"
        ),
    }


def export_model_a_reviews(
    output_path: str | Path = LABEL_EXPORT_PATH,
    database_path: Path = DATABASE_PATH,
) -> Path:
    reviews = list_model_a_reviews(path=database_path)
    columns = [
        "candidate_id",
        "base_station",
        "sector",
        "candidate_timestamp",
        "model_prediction",
        "model_score",
        "candidate_type",
        "queue_type",
        "sampling_weight",
        "review_decision",
        "ground_truth_label",
        "confirmed_fault_type",
        "label_source",
        "alarm_id",
        "evidence_reference",
        "review_notes",
        "reviewer",
        "reviewed_at",
        "created_at",
        "updated_at",
        "source_snapshot_json",
    ]
    records = []
    for review in reviews:
        row = dict(review)
        row["source_snapshot_json"] = json.dumps(
            row.pop("source_snapshot"), ensure_ascii=False, sort_keys=True
        )
        records.append(row)
    frame = pd.DataFrame(records, columns=columns)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, encoding="utf-8-sig")
    return destination
