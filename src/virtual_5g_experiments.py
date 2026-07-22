from __future__ import annotations

import csv
import json
import math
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
ALIGNMENT_QC_PATH = PROJECT_ROOT / "reports" / "virtual_5g_alignment_quality.json"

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
        "defaults": {
            "dl_attenuation_db": 8.0,
            "ul_attenuation_db": 8.0,
            "noise_amplitude": 0.02,
        },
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

SCENARIO_SEVERITY_PROFILES: dict[str, dict[str, dict[str, float]]] = {
    "normal": {"baseline": {}},
    "weak_coverage": {
        # Pure attenuation can be hidden by UE automatic gain control.  The
        # paired noise floor makes the reduced link margin observable while
        # retaining attenuation as the primary weak-coverage cause.
        "low": {
            "dl_attenuation_db": 4.0,
            "ul_attenuation_db": 4.0,
            "noise_amplitude": 0.01,
        },
        "medium": {
            "dl_attenuation_db": 8.0,
            "ul_attenuation_db": 8.0,
            "noise_amplitude": 0.02,
        },
        "high": {
            "dl_attenuation_db": 12.0,
            "ul_attenuation_db": 12.0,
            "noise_amplitude": 0.04,
        },
    },
    "high_noise": {
        "low": {"noise_amplitude": 0.01},
        "medium": {"noise_amplitude": 0.02},
        "high": {"noise_amplitude": 0.04},
    },
    "narrowband_interference": {
        "low": {"tone_amplitude": 0.015, "tone_frequency_hz": 150_000.0},
        "medium": {"tone_amplitude": 0.03, "tone_frequency_hz": 150_000.0},
        "high": {"tone_amplitude": 0.06, "tone_frequency_hz": 150_000.0},
    },
    "wideband_interference": {
        "low": {"noise_amplitude": 0.02},
        "medium": {"noise_amplitude": 0.04},
        "high": {"noise_amplitude": 0.08},
    },
    "burst_interference": {
        "low": {
            "noise_amplitude": 0.025,
            "burst_on_seconds": 0.25,
            "burst_off_seconds": 1.75,
        },
        "medium": {
            "noise_amplitude": 0.05,
            "burst_on_seconds": 0.5,
            "burst_off_seconds": 1.5,
        },
        "high": {
            "noise_amplitude": 0.08,
            "burst_on_seconds": 1.0,
            "burst_off_seconds": 1.0,
        },
    },
}

LABEL_FIELDS = (
    "campaign_id",
    "experiment_id",
    "experiment_repetition",
    "fault_severity",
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


def resolve_scenario_parameters(scenario: str, severity: str) -> dict[str, float]:
    if scenario not in SCENARIO_SEVERITY_PROFILES:
        raise ValueError(f"Unsupported virtual 5G scenario: {scenario}")
    profiles = SCENARIO_SEVERITY_PROFILES[scenario]
    if severity not in profiles:
        choices = ", ".join(profiles)
        raise ValueError(
            f"Unsupported severity {severity!r} for {scenario}; choose from {choices}"
        )
    return dict(profiles[severity])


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
    campaign_id: str | None = None,
    repetition: int | None = None,
    severity: str | None = None,
) -> dict[str, object]:
    if scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unsupported virtual 5G scenario: {scenario}")
    spec = SCENARIO_SPECS[scenario]
    resolved_parameters = dict(spec["defaults"])
    resolved_parameters.update(parameters or {})
    resolved_severity = severity or ("baseline" if scenario == "normal" else "custom")
    return {
        "schema_version": "1.1",
        "campaign_id": campaign_id,
        "experiment_id": experiment_id or f"exp-{uuid.uuid4().hex[:12]}",
        "repetition": repetition,
        "scenario": scenario,
        "severity": resolved_severity,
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


def recover_stale_active_experiment(
    *,
    active_path: str | Path = ACTIVE_EXPERIMENT_PATH,
    log_path: str | Path = EXPERIMENT_LOG_PATH,
    reason: str = "stale_active_experiment_recovered",
) -> dict[str, object] | None:
    active = Path(active_path)
    if not active.exists():
        return None
    try:
        experiment = json.loads(active.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        active.unlink(missing_ok=True)
        return {
            "status": "discarded_unreadable_active_state",
            "recovery_reason": reason,
        }
    recovered = dict(experiment)
    recovered["recovery_reason"] = reason
    return finish_experiment(
        recovered,
        status="failed",
        log_path=log_path,
        active_path=active,
    )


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
        if experiment.get("status") != "completed":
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
        try:
            timestamp = parse_timestamp(source_record["timestamp"])
        except (TypeError, ValueError):
            continue
        matches = [
            (started, ended, experiment)
            for started, ended, experiment in intervals
            if started <= timestamp <= ended
        ]
        if len(matches) != 1:
            continue
        started, ended, experiment = matches[0]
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
                "campaign_id": experiment.get("campaign_id"),
                "experiment_id": experiment["experiment_id"],
                "experiment_repetition": experiment.get("repetition"),
                "fault_severity": experiment.get("severity", "custom"),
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


def audit_time_alignment(
    kpi_records: Iterable[Mapping[str, object]],
    experiments: Sequence[Mapping[str, object]],
    *,
    transition_guard_seconds: float = 3.0,
) -> dict[str, object]:
    if transition_guard_seconds < 0:
        raise ValueError("transition_guard_seconds must be non-negative")
    records = list(kpi_records)
    intervals = _eligible_experiment_intervals(experiments)
    invalid_interval_count = 0
    for experiment in experiments:
        if experiment.get("status") != "completed":
            continue
        try:
            started = parse_timestamp(experiment.get("started_at"))
            ended = parse_timestamp(experiment.get("ended_at"))
        except (TypeError, ValueError):
            invalid_interval_count += 1
            continue
        if ended <= started:
            invalid_interval_count += 1

    overlap_pairs = 0
    for index, (started, ended, _experiment) in enumerate(intervals):
        for next_started, next_ended, _next_experiment in intervals[index + 1 :]:
            if next_started > ended:
                break
            if max(started, next_started) <= min(ended, next_ended):
                overlap_pairs += 1

    parsed_in_source_order: list[datetime] = []
    missing_timestamp_count = 0
    invalid_timestamp_count = 0
    duplicate_timestamp_count = 0
    outside_experiment_count = 0
    multiple_interval_match_count = 0
    transition_guard_excluded_count = 0
    eligible_count = 0
    per_scenario: dict[str, int] = {}
    seen_timestamps: set[datetime] = set()
    for record in records:
        raw_timestamp = record.get("timestamp")
        if raw_timestamp in {None, ""}:
            missing_timestamp_count += 1
            continue
        try:
            timestamp = parse_timestamp(raw_timestamp)
        except (TypeError, ValueError):
            invalid_timestamp_count += 1
            continue
        parsed_in_source_order.append(timestamp)
        if timestamp in seen_timestamps:
            duplicate_timestamp_count += 1
        seen_timestamps.add(timestamp)
        matches = [
            interval
            for interval in intervals
            if interval[0] <= timestamp <= interval[1]
        ]
        if not matches:
            outside_experiment_count += 1
            continue
        if len(matches) > 1:
            multiple_interval_match_count += 1
            continue
        started, ended, experiment = matches[0]
        if (
            (timestamp - started).total_seconds() < transition_guard_seconds
            or (ended - timestamp).total_seconds() < transition_guard_seconds
        ):
            transition_guard_excluded_count += 1
            continue
        eligible_count += 1
        scenario = str(experiment.get("scenario", "unknown"))
        per_scenario[scenario] = per_scenario.get(scenario, 0) + 1

    monotonic_regressions = sum(
        current < previous
        for previous, current in zip(
            parsed_in_source_order,
            parsed_in_source_order[1:],
        )
    )
    ordered_unique = sorted(set(parsed_in_source_order))
    gaps = [
        (current - previous).total_seconds()
        for previous, current in zip(ordered_unique, ordered_unique[1:])
    ]
    p95_gap = None
    if gaps:
        ordered_gaps = sorted(gaps)
        p95_index = min(len(ordered_gaps) - 1, math.ceil(0.95 * len(ordered_gaps)) - 1)
        p95_gap = ordered_gaps[p95_index]

    warnings: list[str] = []
    if not intervals:
        warnings.append("No completed experiment intervals are available for labeling.")
    if invalid_interval_count:
        warnings.append("Completed experiment manifests contain invalid time intervals.")
    if overlap_pairs or multiple_interval_match_count:
        warnings.append("Experiment intervals overlap; ambiguous KPI rows are excluded.")
    if missing_timestamp_count or invalid_timestamp_count:
        warnings.append("Some KPI rows have missing or invalid timestamps and are excluded.")
    if monotonic_regressions:
        warnings.append("KPI rows are not monotonic in source order; output is sorted by timestamp.")
    if duplicate_timestamp_count:
        warnings.append("Duplicate KPI timestamps were retained and counted for audit.")
    if eligible_count == 0:
        warnings.append("No KPI rows remain eligible after interval and transition checks.")

    hard_error = not intervals or invalid_interval_count > 0 or overlap_pairs > 0
    return {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "quality_status": "error" if hard_error else ("warning" if warnings else "ok"),
        "source_kpi_rows": len(records),
        "valid_timestamp_rows": len(parsed_in_source_order),
        "missing_timestamp_rows": missing_timestamp_count,
        "invalid_timestamp_rows": invalid_timestamp_count,
        "duplicate_timestamp_rows": duplicate_timestamp_count,
        "source_order_regressions": monotonic_regressions,
        "completed_experiment_intervals": len(intervals),
        "excluded_incomplete_experiments": sum(
            experiment.get("status") != "completed" for experiment in experiments
        ),
        "invalid_experiment_intervals": invalid_interval_count,
        "overlapping_interval_pairs": overlap_pairs,
        "ambiguous_interval_rows": multiple_interval_match_count,
        "outside_experiment_rows": outside_experiment_count,
        "transition_guard_excluded_rows": transition_guard_excluded_count,
        "eligible_rows": eligible_count,
        "eligible_rows_per_scenario": per_scenario,
        "transition_guard_seconds": transition_guard_seconds,
        "sampling_gap_seconds": {
            "median": statistics.median(gaps) if gaps else None,
            "p95": p95_gap,
            "max": max(gaps) if gaps else None,
        },
        "warnings": warnings,
        "scientific_boundary": (
            "Only completed, non-overlapping controlled experiment intervals may create labels."
        ),
    }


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
    alignment_report_path: str | Path = ALIGNMENT_QC_PATH,
    transition_guard_seconds: float = 3.0,
) -> list[dict[str, object]]:
    source = Path(kpi_path)
    if not source.exists():
        raise FileNotFoundError(f"Virtual 5G KPI file not found: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        source_fields = list(reader.fieldnames or [])
        records = list(reader)
    experiments = load_experiments(experiment_path)
    quality_report = audit_time_alignment(
        records,
        experiments,
        transition_guard_seconds=transition_guard_seconds,
    )
    aligned = align_kpi_records(
        records,
        experiments,
        transition_guard_seconds=transition_guard_seconds,
    )
    _write_csv(Path(output_path), aligned, (*source_fields, *LABEL_FIELDS))
    _atomic_json_write(Path(alignment_report_path), quality_report)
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

    def lower_threshold(field: str, minimum_drop: float) -> float | None:
        median, mad = _robust_location(
            [
                value
                for row in baseline
                if (value := _as_float(row.get(field))) is not None
            ]
        )
        return (
            median - max(minimum_drop, 6.0 * (mad or 0.0))
            if median is not None
            else None
        )

    def upper_threshold(field: str, minimum_rise: float) -> float | None:
        median, mad = _robust_location(
            [
                value
                for row in baseline
                if (value := _as_float(row.get(field))) is not None
            ]
        )
        return (
            median + max(minimum_rise, 6.0 * (mad or 0.0))
            if median is not None
            else None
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
        "pusch_snr_db_min": lower_threshold("pusch_snr_db", 3.0),
        "pusch_rsrp_db_min": lower_threshold("pusch_rsrp_db", 6.0),
        "ue_sinr_db_min": lower_threshold("ue_sinr_db", 3.0),
        "ue_rsrp_dbm_min": lower_threshold("ue_rsrp_dbm", 6.0),
        "cqi_min": lower_threshold("cqi", 3.0),
        "dl_mcs_min": lower_threshold("dl_mcs", 4.0),
        "ul_mcs_min": lower_threshold("ul_mcs", 4.0),
        "dl_bler_max": upper_threshold("dl_bler", 0.05),
        "ul_bler_max": upper_threshold("ul_bler", 0.05),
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

        for field, threshold_name, label in (
            ("pusch_snr_db", "pusch_snr_db_min", "uplink PUSCH SNR dropped"),
            ("pusch_rsrp_db", "pusch_rsrp_db_min", "uplink PUSCH RSRP dropped"),
            ("ue_sinr_db", "ue_sinr_db_min", "UE downlink SINR dropped"),
            ("ue_rsrp_dbm", "ue_rsrp_dbm_min", "UE RSRP dropped"),
            ("cqi", "cqi_min", "CQI dropped"),
            ("dl_mcs", "dl_mcs_min", "downlink MCS dropped"),
            ("ul_mcs", "ul_mcs_min", "uplink MCS dropped"),
        ):
            value = _as_float(row.get(field))
            threshold = thresholds[threshold_name]
            if value is not None and threshold is not None and value < threshold:
                reasons.append(f"{label} below the normal calibration threshold")

        for field, threshold_name, label in (
            ("dl_bler", "dl_bler_max", "downlink BLER rose"),
            ("ul_bler", "ul_bler_max", "uplink BLER rose"),
        ):
            value = _as_float(row.get(field))
            threshold = thresholds[threshold_name]
            if value is not None and threshold is not None and value > threshold:
                reasons.append(f"{label} above the normal calibration threshold")

        baseline_has_phy = any(
            _as_bool(item.get("phy_metrics_available")) is True for item in baseline
        )
        if (
            baseline_has_phy
            and _as_bool(row.get("phy_metrics_available")) is False
        ):
            reasons.append("srsRAN PHY metrics stream became unavailable")

        row["detector_calibration_window"] = index in calibration_indices
        row["prediction_is_anomaly"] = bool(reasons)
        row["prediction_score"] = round(min(1.0, len(reasons) / 4.0), 4)
        row["prediction_reasons"] = json.dumps(reasons, ensure_ascii=False)
        detected.append(row)
    return detected, thresholds


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _wilson_interval(successes: int, total: int, z: float = 1.959964) -> list[float] | None:
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


def _run_rate_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        experiment_id = str(row.get("experiment_id") or "unknown")
        grouped.setdefault(experiment_id, []).append(row)
    rates = [
        sum(_as_bool(row.get("prediction_is_anomaly")) is True for row in run_rows)
        / len(run_rows)
        for run_rows in grouped.values()
        if run_rows
    ]
    predicted = sum(
        _as_bool(row.get("prediction_is_anomaly")) is True for row in rows
    )
    return {
        "experiment_runs": len(rates),
        "run_detection_rate_mean": round(statistics.mean(rates), 6) if rates else None,
        "run_detection_rate_stdev": (
            round(statistics.stdev(rates), 6) if len(rates) >= 2 else None
        ),
        "pooled_detection_rate_wilson_95": _wilson_interval(predicted, len(rows)),
    }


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
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)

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
            **_run_rate_summary(scenario_rows),
        }

    per_severity: dict[str, dict[str, object]] = {}
    severity_keys = sorted(
        {
            (
                str(row.get("ground_truth_label", "unknown")),
                str(row.get("fault_severity") or "custom"),
            )
            for row in eligible
        }
    )
    for scenario, severity in severity_keys:
        severity_rows = [
            row
            for row in eligible
            if str(row.get("ground_truth_label")) == scenario
            and str(row.get("fault_severity") or "custom") == severity
        ]
        predicted = sum(
            _as_bool(row.get("prediction_is_anomaly")) is True
            for row in severity_rows
        )
        per_severity[f"{scenario}:{severity}"] = {
            "scenario": scenario,
            "label_zh": SCENARIO_SPECS.get(scenario, {}).get("label_zh", scenario),
            "severity": severity,
            "samples": len(severity_rows),
            "predicted_anomalies": predicted,
            "detection_rate": _safe_ratio(predicted, len(severity_rows)),
            **_run_rate_summary(severity_rows),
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
    elif precision is None:
        limitations.append(
            "Precision is undefined because the detector emitted no positive predictions; "
            "Recall and F1 are reported as zero where defined by the confusion matrix."
        )
    report: dict[str, object] = {
        "schema_version": "1.1",
        "created_at": utc_now(),
        "detector": "virtual_lab_transparent_rules_v2_phy",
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
        "metric_confidence_intervals_95": {
            "precision_wilson": _wilson_interval(tp, tp + fp),
            "recall_wilson": _wilson_interval(tp, tp + fn),
            "accuracy_wilson": _wilson_interval(tp + tn, len(eligible)),
        },
        "thresholds": thresholds,
        "per_scenario": per_scenario,
        "per_severity": per_severity,
        "campaign_summary": {
            "campaign_count": len(
                {
                    str(row.get("campaign_id"))
                    for row in eligible
                    if row.get("campaign_id")
                }
            ),
            "experiment_count": len(
                {
                    str(row.get("experiment_id"))
                    for row in eligible
                    if row.get("experiment_id")
                }
            ),
            "repetitions": sorted(
                {
                    int(value)
                    for row in eligible
                    if (value := _as_float(row.get("experiment_repetition")))
                    is not None
                }
            ),
        },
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
    alignment_report_path: str | Path = ALIGNMENT_QC_PATH,
    campaign_id: str | None = None,
) -> dict[str, object]:
    source = Path(labeled_path)
    if not source.exists():
        raise FileNotFoundError(f"Labeled virtual 5G KPI file not found: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        source_fields = list(reader.fieldnames or [])
        all_rows = list(reader)
    rows = (
        [row for row in all_rows if str(row.get("campaign_id")) == campaign_id]
        if campaign_id is not None
        else all_rows
    )
    if campaign_id is not None and not rows:
        raise ValueError(f"No labeled KPI rows found for campaign {campaign_id}")
    report, detected = evaluate_virtual_lab_records(rows)
    report["evaluation_scope"] = {
        "campaign_id": campaign_id,
        "source_rows": len(all_rows),
        "evaluated_rows": len(rows),
    }
    alignment_source = Path(alignment_report_path)
    if alignment_source.exists():
        try:
            report["alignment_quality"] = json.loads(
                alignment_source.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            report["alignment_quality"] = {
                "quality_status": "error",
                "warnings": ["Alignment quality report could not be read."],
            }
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


def load_latest_alignment_quality(
    path: str | Path = ALIGNMENT_QC_PATH,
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
        "alignment_quality": load_latest_alignment_quality(),
        "supported_scenarios": {
            key: {
                "label_zh": value["label_zh"],
                "domain": value["domain"],
                "is_fault": value["is_fault"],
                "defaults": value["defaults"],
                "severity_profiles": SCENARIO_SEVERITY_PROFILES[key],
            }
            for key, value in SCENARIO_SPECS.items()
        },
        "memory_stop_threshold_percent": 88.0,
        "minimum_available_gb": 1.5,
        "scientific_boundary": (
            "Virtual injected ground truth is kept separate from commercial fault labels."
        ),
    }
