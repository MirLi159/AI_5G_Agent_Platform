from __future__ import annotations

import csv
import json
import statistics
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_LOG_PATH = (
    PROJECT_ROOT / "data" / "processed" / "virtual_5g_experiments.jsonl"
)
ACTIVE_EXPERIMENT_PATH = (
    PROJECT_ROOT / "data" / "runtime" / "virtual_5g_active_experiment.json"
)
LABELED_KPI_PATH = (
    PROJECT_ROOT / "data" / "processed" / "virtual_5g_kpi_labeled.csv"
)
PREDICTION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "virtual_5g_kpi_predictions.csv"
)
EVALUATION_PATH = PROJECT_ROOT / "reports" / "virtual_5g_fault_evaluation.json"

SCENARIO_SPECS: dict[str, dict[str, object]] = {
    "normal": {
        "label_zh": "正常基线",
        "domain": "baseline",
        "is_fault": False,
        "defaults": {},
    },
    "weak_coverage": {
        "label_zh": "弱覆盖",
        "domain": "radio",
        "is_fault": True,
        "defaults": {"dl_attenuation_db": 8.0, "ul_attenuation_db": 8.0},
    },
    "high_noise": {
        "label_zh": "高噪声",
        "domain": "radio",
        "is_fault": True,
        "defaults": {"noise_amplitude": 0.02},
    },
    "narrowband_interference": {
        "label_zh": "窄带干扰",
        "domain": "radio",
        "is_fault": True,
        "defaults": {
            "tone_amplitude": 0.03,
            "tone_frequency_hz": 150_000.0,
        },
    },
    "wideband_interference": {
        "label_zh": "宽带干扰",
        "domain": "radio",
        "is_fault": True,
        "defaults": {"noise_amplitude": 0.04},
    },
    "burst_interference": {
        "label_zh": "突发干扰",
        "domain": "radio",
        "is_fault": True,
        "defaults": {
            "noise_amplitude": 0.05,
            "burst_on_seconds": 0.5,
            "burst_off_seconds": 1.5,
        },
    },
}

LABEL_FIELDS = (
    "experiment_id",
    "experiment_started_at",
    "experiment_ended_at",
    "ground_truth_label",
    "ground_truth_label_zh",
    "ground_truth_is_fault",
    "label_eligible",
    "transition_guard_seconds",
    "label_source",
    "fault_parameters",
)
PREDICTION_FIELDS = (
    "detector_calibration_window",
    "prediction_is_anomaly",
    "prediction_score",
    "prediction_reasons",
)


def utc_now() -> str:
    return datetime.now().astimezone().isoformat()


def parse_timestamp(value: object) -> datetime:
    text = str(value).strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.astimezone()


def _atomic_json_write(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def create_experiment(
    scenario: str,
    *,
    parameters: Mapping[str, float] | None = None,
    started_at: str | None = None,
    experiment_id: str | None = None,
) -> dict[str, object]:
    if scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unsupported virtual 5G scenario: {scenario}")
    spec = SCENARIO_SPECS[scenario]
    resolved_parameters = dict(spec["defaults"])
    resolved_parameters.update(parameters or {})
    return {
        "schema_version": "1.0",
        "experiment_id": experiment_id or f"exp-{uuid.uuid4().hex[:12]}",
        "scenario": scenario,
        "label_zh": spec["label_zh"],
        "domain": spec["domain"],
        "is_fault": spec["is_fault"],
        "parameters": resolved_parameters,
        "started_at": started_at or utc_now(),
        "ended_at": None,
        "status": "running",
        "label_source": "controlled_virtual_rf_injection",
        "scientific_scope": (
            "Ground truth records a controlled virtual GNU Radio injection. "
            "It is not a commercial network alarm or a field-confirmed fault."
        ),
    }


def mark_experiment_active(
    experiment: Mapping[str, object],
    *,
    path: str | Path = ACTIVE_EXPERIMENT_PATH,
) -> Path:
    target = Path(path)
    _atomic_json_write(target, experiment)
    return target


def finish_experiment(
    experiment: Mapping[str, object],
    *,
    status: str = "completed",
    ended_at: str | None = None,
    log_path: str | Path = EXPERIMENT_LOG_PATH,
    active_path: str | Path = ACTIVE_EXPERIMENT_PATH,
) -> dict[str, object]:
    if status not in {"completed", "memory_guard_stop", "failed"}:
        raise ValueError(f"Unsupported experiment status: {status}")
    completed = dict(experiment)
    completed["status"] = status
    completed["ended_at"] = ended_at or utc_now()
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(completed, ensure_ascii=False, sort_keys=True))
        handle.write("\n")

    active = Path(active_path)
    if active.exists():
        try:
            payload = json.loads(active.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if payload.get("experiment_id") == completed.get("experiment_id"):
            active.unlink(missing_ok=True)
    return completed


def load_experiments(
    path: str | Path = EXPERIMENT_LOG_PATH,
) -> list[dict[str, object]]:
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, object]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid experiment manifest JSON on line {line_number}"
                ) from error
            if payload.get("scenario") not in SCENARIO_SPECS:
                raise ValueError(
                    f"Unknown scenario in experiment manifest: {payload.get('scenario')}"
                )
            records.append(payload)
    return records


def _eligible_experiment_intervals(
    experiments: Sequence[Mapping[str, object]],
) -> list[tuple[datetime, datetime, Mapping[str, object]]]:
    intervals = []
    for experiment in experiments:
        if experiment.get("status") not in {"completed", "memory_guard_stop"}:
            continue
        if not experiment.get("started_at") or not experiment.get("ended_at"):
            continue
        started = parse_timestamp(experiment["started_at"])
        ended = parse_timestamp(experiment["ended_at"])
        if ended > started:
            intervals.append((started, ended, experiment))
    return sorted(intervals, key=lambda item: item[0])


def align_kpi_records(
    kpi_records: Iterable[Mapping[str, object]],
    experiments: Sequence[Mapping[str, object]],
    *,
    transition_guard_seconds: float = 3.0,
) -> list[dict[str, object]]:
    if transition_guard_seconds < 0:
        raise ValueError("transition_guard_seconds must be non-negative")
    intervals = _eligible_experiment_intervals(experiments)
    aligned: list[dict[str, object]] = []
    for source_record in kpi_records:
        if not source_record.get("timestamp"):
            continue
        timestamp = parse_timestamp(source_record["timestamp"])
        match = next(
            (
                (started, ended, experiment)
                for started, ended, experiment in intervals
                if started <= timestamp <= ended
            ),
            None,
        )
        if match is None:
            continue
        started, ended, experiment = match
        distance_from_start = (timestamp - started).total_seconds()
        distance_to_end = (ended - timestamp).total_seconds()
        label_eligible = (
            distance_from_start >= transition_guard_seconds
            and distance_to_end >= transition_guard_seconds
        )
        scenario = str(experiment["scenario"])
        spec = SCENARIO_SPECS[scenario]
        record = dict(source_record)
        record.update(
            {
                "experiment_id": experiment["experiment_id"],
                "experiment_started_at": experiment["started_at"],
                "experiment_ended_at": experiment["ended_at"],
                "ground_truth_label": scenario,
                "ground_truth_label_zh": spec["label_zh"],
                "ground_truth_is_fault": bool(spec["is_fault"]),
                "label_eligible": label_eligible,
                "transition_guard_seconds": transition_guard_seconds,
                "label_source": "controlled_virtual_rf_injection",
                "fault_parameters": json.dumps(
                    experiment.get("parameters", {}),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
        aligned.append(record)
    return sorted(aligned, key=lambda item: parse_timestamp(item["timestamp"]))


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def align_kpi_files(
    kpi_path: str | Path,
    *,
    experiment_path: str | Path = EXPERIMENT_LOG_PATH,
    output_path: str | Path = LABELED_KPI_PATH,
    transition_guard_seconds: float = 3.0,
) -> list[dict[str, object]]:
    source = Path(kpi_path)
    if not source.exists():
        raise FileNotFoundError(f"Virtual 5G KPI file not found: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        source_fields = list(reader.fieldnames or [])
        records = list(reader)
    aligned = align_kpi_records(
        records,
        load_experiments(experiment_path),
        transition_guard_seconds=transition_guard_seconds,
    )
    _write_csv(Path(output_path), aligned, (*source_fields, *LABEL_FIELDS))
    return aligned


def _as_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


def _as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return None


def _robust_location(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    return median, statistics.median(deviations)


def detect_virtual_lab_anomalies(
    rows: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, float | None]]:
    baseline_candidates = [
        (index, row)
        for index, row in enumerate(rows)
        if _as_bool(row.get("label_eligible")) is True
        and _as_bool(row.get("ground_truth_is_fault")) is False
    ]
    baseline_candidates.sort(key=lambda item: parse_timestamp(item[1]["timestamp"]))
    calibration_count = max(1, len(baseline_candidates) // 2) if baseline_candidates else 0
    calibration_indices = {
        index for index, _row in baseline_candidates[:calibration_count]
    }
    baseline = [row for _index, row in baseline_candidates[:calibration_count]]
    loss_median, loss_mad = _robust_location(
        [
            value
            for row in baseline
            if (value := _as_float(row.get("gateway_ping_loss_pct"))) is not None
        ]
    )
    rtt_median, rtt_mad = _robust_location(
        [
            value
            for row in baseline
            if (value := _as_float(row.get("gateway_ping_average_ms"))) is not None
        ]
    )
    quality_median, quality_mad = _robust_location(
        [
            value
            for row in baseline
            if (value := _as_float(row.get("quality_score"))) is not None
        ]
    )
    thresholds: dict[str, float | None] = {
        "gateway_ping_loss_pct": (
            max(5.0, loss_median + max(5.0, 6.0 * (loss_mad or 0.0)))
            if loss_median is not None
            else 5.0
        ),
        "gateway_ping_average_ms": (
            max(
                rtt_median * 3.0,
                rtt_median + max(10.0, 6.0 * (rtt_mad or 0.0)),
            )
            if rtt_median is not None
            else None
        ),
        "quality_score_min": (
            quality_median - max(10.0, 6.0 * (quality_mad or 0.0))
            if quality_median is not None
            else 60.0
        ),
    }

    detected: list[dict[str, object]] = []
    for index, source in enumerate(rows):
        row = dict(source)
        reasons: list[str] = []
        for field, label in (
            ("gnb_log_connected", "gNB connection evidence missing"),
            ("ue_log_registered", "UE registration evidence missing"),
            ("ue_log_pdu_session", "PDU session evidence missing"),
        ):
            if _as_bool(row.get(field)) is False:
                reasons.append(label)

        running = _as_float(row.get("running_container_count"))
        expected = _as_float(row.get("expected_container_count"))
        if running is not None and expected is not None and running < expected:
            reasons.append("required container count dropped")

        loss = _as_float(row.get("gateway_ping_loss_pct"))
        if loss is not None and loss > float(thresholds["gateway_ping_loss_pct"] or 5.0):
            reasons.append("gateway packet loss exceeded the baseline threshold")
        rtt = _as_float(row.get("gateway_ping_average_ms"))
        if (
            rtt is not None
            and thresholds["gateway_ping_average_ms"] is not None
            and rtt > float(thresholds["gateway_ping_average_ms"])
        ):
            reasons.append("gateway RTT exceeded the robust baseline threshold")
        quality = _as_float(row.get("quality_score"))
        if (
            quality is not None
            and thresholds["quality_score_min"] is not None
            and quality < float(thresholds["quality_score_min"])
        ):
            reasons.append("runtime quality score fell below the robust baseline")

        row["detector_calibration_window"] = index in calibration_indices
        row["prediction_is_anomaly"] = bool(reasons)
        row["prediction_score"] = round(min(1.0, len(reasons) / 4.0), 4)
        row["prediction_reasons"] = json.dumps(reasons, ensure_ascii=False)
        detected.append(row)
    return detected, thresholds


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _agent_interpretation(
    *,
    metrics: Mapping[str, float | None],
    confusion: Mapping[str, int],
    per_scenario: Mapping[str, Mapping[str, object]],
    has_normal: bool,
    has_fault: bool,
) -> dict[str, object]:
    f1 = metrics.get("f1")
    if not has_normal or not has_fault or f1 is None:
        conclusion = "评估证据不足：必须同时完成正常基线和至少一种故障实验。"
        confidence = 0.0
    elif f1 >= 0.8:
        conclusion = "虚拟实验检测器在当前受控场景中达到较稳定的综合检出效果。"
        confidence = 0.75
    elif f1 >= 0.5:
        conclusion = "虚拟实验检测器能够发现部分故障，但仍存在明显漏报或误报。"
        confidence = 0.55
    else:
        conclusion = "虚拟实验检测器当前区分能力较弱，需要增加 KPI 或调整阈值。"
        confidence = 0.35

    weak_scenarios = [
        str(values.get("label_zh", scenario))
        for scenario, values in per_scenario.items()
        if SCENARIO_SPECS.get(scenario, {}).get("is_fault")
        and (values.get("detection_rate") is None or float(values["detection_rate"]) < 0.8)
    ]
    recommendations = [
        "核对故障开始和结束过渡区，避免将切换瞬间用于评分。",
        "检查丢包、RTT、注册、PDU 会话与容器状态证据是否完整。",
    ]
    if weak_scenarios:
        recommendations.append("优先补充或调参场景：" + "、".join(weak_scenarios))
    return {
        "conclusion": conclusion,
        "confidence": confidence,
        "evidence": [
            f"TP={confusion['tp']}, FP={confusion['fp']}, "
            f"FN={confusion['fn']}, TN={confusion['tn']}",
            f"Precision={metrics.get('precision')}, Recall={metrics.get('recall')}, F1={f1}",
        ],
        "recommended_checks": recommendations,
        "boundary": (
            "This interpretation is limited to controlled virtual experiments and "
            "must not be presented as commercial-network fault accuracy."
        ),
    }


def evaluate_virtual_lab_records(
    rows: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    detected, thresholds = detect_virtual_lab_anomalies(rows)
    eligible = [
        row
        for row in detected
        if _as_bool(row.get("label_eligible")) is True
        and _as_bool(row.get("detector_calibration_window")) is not True
        and _as_bool(row.get("ground_truth_is_fault")) is not None
    ]
    tp = sum(
        _as_bool(row["ground_truth_is_fault"]) is True
        and _as_bool(row["prediction_is_anomaly"]) is True
        for row in eligible
    )
    fp = sum(
        _as_bool(row["ground_truth_is_fault"]) is False
        and _as_bool(row["prediction_is_anomaly"]) is True
        for row in eligible
    )
    fn = sum(
        _as_bool(row["ground_truth_is_fault"]) is True
        and _as_bool(row["prediction_is_anomaly"]) is False
        for row in eligible
    )
    tn = sum(
        _as_bool(row["ground_truth_is_fault"]) is False
        and _as_bool(row["prediction_is_anomaly"]) is False
        for row in eligible
    )
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = (
        round(2.0 * precision * recall / (precision + recall), 6)
        if precision is not None and recall is not None and precision + recall
        else None
    )

    per_scenario: dict[str, dict[str, object]] = {}
    for scenario in SCENARIO_SPECS:
        scenario_rows = [row for row in eligible if row.get("ground_truth_label") == scenario]
        if not scenario_rows:
            continue
        predicted = sum(
            _as_bool(row.get("prediction_is_anomaly")) is True
            for row in scenario_rows
        )
        per_scenario[scenario] = {
            "label_zh": SCENARIO_SPECS[scenario]["label_zh"],
            "samples": len(scenario_rows),
            "predicted_anomalies": predicted,
            "detection_rate": _safe_ratio(predicted, len(scenario_rows)),
        }

    has_normal = any(
        _as_bool(row.get("ground_truth_is_fault")) is False for row in eligible
    )
    has_fault = any(
        _as_bool(row.get("ground_truth_is_fault")) is True for row in eligible
    )
    limitations = [
        "Metrics validate a transparent virtual-lab rule detector, not models A/B1/B2.",
        "Injected labels are controlled experimental ground truth, not commercial alarms.",
        "The earliest half of eligible normal windows calibrates thresholds and is excluded from scoring.",
    ]
    if not has_normal or not has_fault:
        limitations.append(
            "Both eligible normal and fault windows are required before Precision/Recall/F1 are interpretable."
        )
    report: dict[str, object] = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "detector": "virtual_lab_transparent_rules_v1",
        "calibration_samples": sum(
            _as_bool(row.get("detector_calibration_window")) is True
            for row in detected
        ),
        "eligible_samples": len(eligible),
        "class_coverage": {"normal": has_normal, "fault": has_fault},
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "metrics": {
            "precision": precision if has_normal and has_fault else None,
            "recall": recall if has_normal and has_fault else None,
            "f1": f1 if has_normal and has_fault else None,
            "accuracy": _safe_ratio(tp + tn, len(eligible)),
        },
        "thresholds": thresholds,
        "per_scenario": per_scenario,
        "limitations": limitations,
    }
    report["agent_interpretation"] = _agent_interpretation(
        metrics=report["metrics"],
        confusion=report["confusion_matrix"],
        per_scenario=per_scenario,
        has_normal=has_normal,
        has_fault=has_fault,
    )
    return report, detected


def evaluate_virtual_lab_file(
    labeled_path: str | Path = LABELED_KPI_PATH,
    *,
    prediction_path: str | Path = PREDICTION_PATH,
    report_path: str | Path = EVALUATION_PATH,
) -> dict[str, object]:
    source = Path(labeled_path)
    if not source.exists():
        raise FileNotFoundError(f"Labeled virtual 5G KPI file not found: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        source_fields = list(reader.fieldnames or [])
        rows = list(reader)
    report, detected = evaluate_virtual_lab_records(rows)
    _write_csv(
        Path(prediction_path),
        detected,
        (*source_fields, *PREDICTION_FIELDS),
    )
    _atomic_json_write(Path(report_path), report)
    return report


def load_latest_evaluation(
    path: str | Path = EVALUATION_PATH,
) -> dict[str, object] | None:
    target = Path(path)
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def experiment_status() -> dict[str, object]:
    active = None
    if ACTIVE_EXPERIMENT_PATH.exists():
        try:
            active = json.loads(ACTIVE_EXPERIMENT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            active = {"status": "unreadable"}
    completed = load_experiments()
    return {
        "active": active,
        "completed_count": len(completed),
        "latest_completed": completed[-1] if completed else None,
        "evaluation": load_latest_evaluation(),
        "supported_scenarios": {
            key: {
                "label_zh": value["label_zh"],
                "domain": value["domain"],
                "is_fault": value["is_fault"],
                "defaults": value["defaults"],
            }
            for key, value in SCENARIO_SPECS.items()
        },
        "memory_stop_threshold_percent": 93.0,
        "scientific_boundary": (
            "Virtual injected ground truth is kept separate from commercial fault labels."
        ),
    }
