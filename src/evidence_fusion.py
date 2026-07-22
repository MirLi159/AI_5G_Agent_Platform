from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "config" / "evidence_fusion.json"


def load_fusion_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _timezone_from_offset(value: str) -> timezone:
    sign = -1 if value.startswith("-") else 1
    hours, minutes = value.lstrip("+-").split(":", maxsplit=1)
    return timezone(sign * timedelta(hours=int(hours), minutes=int(minutes)))


def _parse_datetime(value: Any, naive_timezone: timezone) -> datetime | None:
    if value in {None, ""}:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive_timezone)
    return parsed.astimezone(timezone.utc)


def _same_identifier(first: Any, second: Any) -> bool | None:
    if first in {None, ""} or second in {None, ""}:
        return None
    return str(first).strip().casefold() == str(second).strip().casefold()


def correlate_modalities(
    event_context: dict[str, Any] | None,
    *,
    has_kpi: bool,
    has_vision: bool,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected_policy = policy or load_fusion_policy()
    context = event_context or {}
    kpi = dict(context.get("kpi") or {})
    vision = dict(context.get("vision") or {})
    tolerance = float(
        context.get(
            "max_time_gap_seconds",
            selected_policy["alignment"]["max_time_gap_seconds"],
        )
    )
    naive_timezone = _timezone_from_offset(
        selected_policy["alignment"].get("naive_timezone_offset", "+00:00")
    )

    result: dict[str, Any] = {
        "status": "not_applicable",
        "site_status": "not_applicable",
        "time_status": "not_applicable",
        "fusion_allowed": False,
        "association_strength": 0.0,
        "max_time_gap_seconds": tolerance,
        "time_gap_seconds": None,
        "reasons": [],
    }
    if not (has_kpi and has_vision):
        result["reasons"].append("仅有一个模态，跨模态对齐不适用")
        return result

    site_match = _same_identifier(kpi.get("site_id"), vision.get("site_id"))
    if site_match is True:
        result["site_status"] = "matched"
    elif site_match is False:
        result["site_status"] = "mismatch"
        result["reasons"].append("KPI 站点 ID 与摄像头站点 ID 不一致")
    else:
        result["site_status"] = "unknown"
        result["reasons"].append("缺少 KPI 或摄像头站点 ID")

    window_start = _parse_datetime(kpi.get("window_start"), naive_timezone)
    window_end = _parse_datetime(kpi.get("window_end"), naive_timezone)
    captured_at = _parse_datetime(vision.get("captured_at"), naive_timezone)
    if window_start and window_end and window_end < window_start:
        window_start, window_end = window_end, window_start
    if window_start and window_end and captured_at:
        if window_start <= captured_at <= window_end:
            gap = 0.0
        else:
            gap = min(
                abs((captured_at - window_start).total_seconds()),
                abs((captured_at - window_end).total_seconds()),
            )
        result["time_gap_seconds"] = round(gap, 3)
        if gap <= tolerance:
            result["time_status"] = "matched"
        else:
            result["time_status"] = "mismatch"
            result["reasons"].append(
                f"视觉时间与 KPI 窗口相差 {gap:.1f} 秒，超过 {tolerance:.1f} 秒"
            )
    else:
        result["time_status"] = "unknown"
        result["reasons"].append("缺少完整 KPI 时间窗或图像采集时间")

    statuses = {result["site_status"], result["time_status"]}
    if "mismatch" in statuses:
        result["status"] = "mismatch"
    elif statuses == {"matched"}:
        result.update(
            status="matched", fusion_allowed=True, association_strength=1.0
        )
    elif "matched" in statuses:
        result.update(
            status="partial", fusion_allowed=True, association_strength=0.65
        )
    else:
        result["status"] = "unknown"
    return result


def _dominant_share(fault_counts: dict[str, Any]) -> float:
    counts = [max(0, int(value)) for value in fault_counts.values()]
    return max(counts, default=0) / max(1, sum(counts))


def _kpi_evidence(
    summary: dict[str, Any] | None, policy: dict[str, Any]
) -> dict[str, Any]:
    if not summary:
        return {
            "available": False,
            "raw_strength": 0.0,
            "reliability": 0.0,
            "effective_strength": 0.0,
            "calibration_status": "not_applicable",
            "factors": [],
        }

    model_key = str(summary.get("model_key") or "unknown")
    rows = max(1, int(summary.get("rows", 1)))
    anomalies = max(0, int(summary.get("fused_anomaly_count", 0)))
    anomaly_rate = anomalies / rows
    reference_rates = {"model_a": 0.05, "model_b1": 0.20, "model_b2": 0.25}
    rate_signal = min(1.0, anomaly_rate / reference_rates.get(model_key, 0.10))
    fault_counts = dict(summary.get("fault_counts") or {})
    raw_strength = (
        min(1.0, 0.15 + 0.55 * rate_signal + 0.30 * _dominant_share(fault_counts))
        if anomalies
        else 0.0
    )
    reliability = float(
        policy["kpi_reliability"].get(
            model_key, policy["kpi_reliability"]["unknown"]
        )
    )
    factors = [
        {
            "factor": "model_evidence_base",
            "effect": round(reliability, 3),
            "reason": f"{model_key} 的验证边界与标签可用性基线",
        }
    ]

    if "data_quality_candidate" in fault_counts:
        penalty = _rule_penalty(policy, "kpi_data_quality_with_fault")
        reliability *= 1.0 - penalty
        factors.append(
            {
                "factor": "data_quality_penalty",
                "effect": round(-penalty, 3),
                "reason": "KPI 数据质量异常可能制造伪异常",
            }
        )
    if model_key == "model_b1" and anomalies:
        abstentions = int(summary.get("source_abstention_count", 0))
        abstention_rate = min(1.0, abstentions / anomalies)
        if abstention_rate:
            effect = 0.25 * abstention_rate
            reliability *= 1.0 - effect
            factors.append(
                {
                    "factor": "source_abstention_penalty",
                    "effect": round(-effect, 3),
                    "reason": "B1 根因来源分类器发生低置信度弃权",
                }
            )

    calibration_status = {
        "model_a": "empirical_evidence_mapping_no_fault_labels",
        "model_b1": "threshold_calibrated_but_probability_uncalibrated",
        "model_b2": "official_score_mapping_no_window_labels",
    }.get(model_key, "uncalibrated")
    calibrated_probability = summary.get("calibrated_anomaly_probability_mean")
    if calibrated_probability is not None:
        raw_strength = min(1.0, max(0.0, float(calibrated_probability)))
        calibration_status = str(
            summary.get("probability_calibration_status")
            or "calibrated_on_labelled_validation_data"
        )

    reliability = min(1.0, max(0.0, reliability))
    return {
        "available": True,
        "model_key": model_key,
        "raw_strength": round(raw_strength, 4),
        "reliability": round(reliability, 4),
        "effective_strength": round(raw_strength * reliability, 4),
        "calibration_status": calibration_status,
        "anomaly_rate": round(anomaly_rate, 6),
        "factors": factors,
    }


def _vision_evidence(
    summary: dict[str, Any] | None, policy: dict[str, Any]
) -> dict[str, Any]:
    if not summary:
        return {
            "available": False,
            "raw_strength": 0.0,
            "reliability": 0.0,
            "effective_strength": 0.0,
            "calibration_status": "not_applicable",
            "factors": [],
        }

    model_scope = str(summary.get("model_scope") or "unknown")
    alerts = list(summary.get("domain_alerts") or [])
    quality = dict(summary.get("quality") or {})
    quality_flags = list(quality.get("quality_flags") or [])
    detections = list(summary.get("detections") or [])
    domain_confidences = [
        float(item.get("confidence", 0.0))
        for item in detections
        if str(item.get("class_name", "")).lower() in {"fire", "smoke"}
    ]
    if domain_confidences:
        raw_strength = max(domain_confidences)
    elif alerts:
        raw_strength = 0.60 if "fire_or_smoke" in alerts else 0.55
    elif quality_flags:
        raw_strength = 0.45
    else:
        raw_strength = 0.0

    reliability = float(
        policy["vision_reliability"].get(
            model_scope, policy["vision_reliability"]["unknown"]
        )
    )
    factors = [
        {
            "factor": "vision_model_base",
            "effect": round(reliability, 3),
            "reason": f"视觉模型范围为 {model_scope}",
        }
    ]
    quality_score = quality.get("quality_score")
    if quality_score is not None:
        quality_multiplier = 0.50 + 0.50 * min(
            1.0, max(0.0, float(quality_score) / 100.0)
        )
        reliability *= quality_multiplier
        factors.append(
            {
                "factor": "image_quality_multiplier",
                "effect": round(quality_multiplier, 3),
                "reason": "OpenCV 图像质量分用于调整视觉证据可靠性",
            }
        )
    if quality_flags and alerts:
        penalty = _rule_penalty(policy, "vision_quality_with_alert")
        reliability *= 1.0 - penalty
        factors.append(
            {
                "factor": "quality_alert_conflict_penalty",
                "effect": round(-penalty, 3),
                "reason": "图像质量异常与视觉告警同时存在",
            }
        )
    if (
        model_scope == "specialized_fire_smoke"
        and summary.get("site_validation_status") != "completed"
    ):
        reliability = min(reliability, 0.55)
        factors.append(
            {
                "factor": "site_validation_cap",
                "effect": 0.55,
                "reason": "烟火模型尚未完成目标机房现场验证",
            }
        )

    reliability = min(1.0, max(0.0, reliability))
    return {
        "available": True,
        "model_scope": model_scope,
        "raw_strength": round(raw_strength, 4),
        "reliability": round(reliability, 4),
        "effective_strength": round(raw_strength * reliability, 4),
        "calibration_status": "detector_confidence_not_incident_probability",
        "quality_flags": quality_flags,
        "factors": factors,
    }


def _rule(policy: dict[str, Any], rule_id: str) -> dict[str, Any]:
    for item in policy.get("conflict_rules", []):
        if item.get("id") == rule_id:
            return dict(item)
    raise KeyError(f"Unknown evidence conflict rule: {rule_id}")


def _rule_penalty(policy: dict[str, Any], rule_id: str) -> float:
    return float(_rule(policy, rule_id).get("penalty", 0.0))


def evaluate_conflicts(
    kpi_summary: dict[str, Any] | None,
    vision_summary: dict[str, Any] | None,
    correlation: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    selected_policy = policy or load_fusion_policy()
    conflicts: list[dict[str, Any]] = []

    if correlation.get("site_status") == "mismatch":
        conflicts.append(_rule(selected_policy, "site_mismatch"))
    if correlation.get("time_status") == "mismatch":
        conflicts.append(_rule(selected_policy, "time_mismatch"))

    kpi_faults = set((kpi_summary or {}).get("fault_counts") or {})
    vision_alerts = set((vision_summary or {}).get("domain_alerts") or [])
    quality_flags = set(
        (vision_summary or {}).get("quality", {}).get("quality_flags") or []
    )
    if vision_alerts and quality_flags:
        conflicts.append(_rule(selected_policy, "vision_quality_with_alert"))
    if "data_quality_candidate" in kpi_faults and len(kpi_faults) > 1:
        conflicts.append(_rule(selected_policy, "kpi_data_quality_with_fault"))
    if "fire_or_smoke" in vision_alerts and kpi_faults:
        conflicts.append(
            _rule(selected_policy, "cross_domain_cooccurrence_noncausal")
        )
    return conflicts


def fuse_evidence(
    kpi_summary: dict[str, Any] | None,
    vision_summary: dict[str, Any] | None,
    event_context: dict[str, Any] | None = None,
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected_policy = policy or load_fusion_policy()
    correlation = correlate_modalities(
        event_context,
        has_kpi=kpi_summary is not None,
        has_vision=vision_summary is not None,
        policy=selected_policy,
    )
    modalities = {
        "kpi": _kpi_evidence(kpi_summary, selected_policy),
        "vision": _vision_evidence(vision_summary, selected_policy),
    }
    conflicts = evaluate_conflicts(
        kpi_summary, vision_summary, correlation, selected_policy
    )
    effective = [
        float(item["effective_strength"])
        for item in modalities.values()
        if item["available"] and float(item["effective_strength"]) > 0
    ]

    if not effective:
        strength = 0.0
        method = "no_positive_evidence"
    elif len(effective) == 1:
        strength = effective[0]
        method = "single_modality_reliability_weighting"
    elif correlation["fusion_allowed"]:
        noisy_or = 1.0
        for value in effective:
            noisy_or *= 1.0 - value
        combined = 1.0 - noisy_or
        association = float(correlation["association_strength"])
        strength = max(effective) + association * (combined - max(effective))
        method = "aligned_reliability_weighted_noisy_or"
    else:
        strength = max(effective)
        method = "independent_modalities_no_cross_modal_boost"

    return {
        "policy_version": selected_policy["version"],
        "fusion_method": method,
        "joint_evidence_strength": round(min(1.0, max(0.0, strength)), 4),
        "calibration_status": "evidence_strength_only_not_fault_probability",
        "probability_interpretation": (
            "The value is an auditable triage evidence strength. It is not a "
            "calibrated probability of a real equipment fault."
        ),
        "correlation": correlation,
        "modality_evidence": modalities,
        "conflicts": conflicts,
    }
