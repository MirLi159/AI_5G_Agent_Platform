from __future__ import annotations

from typing import Any

from src.evidence_fusion import fuse_evidence


FAULT_LABELS = {
    "weak_coverage": "弱覆盖",
    "interference": "无线干扰",
    "congestion": "网络拥塞",
    "unknown_anomaly": "未知 KPI 异常",
    "resource_congestion_candidate": "资源拥塞候选",
    "radio_quality_candidate": "无线质量异常候选",
    "energy_anomaly_candidate": "能耗异常候选",
    "data_drift_candidate": "数据漂移候选",
    "data_quality_candidate": "数据质量候选",
    "spotlight_anomaly": "SpotLight 异常（来源未确定）",
    "spotlight_platform_anomaly": "SpotLight 平台异常候选",
    "spotlight_radio_anomaly": "SpotLight 无线异常候选",
    "spotlight_network_anomaly": "SpotLight 网络异常候选",
    "spotlight_mixed_anomaly": "SpotLight 混合异常候选",
    "jamming": "5G 干扰候选",
    "image_quality_low": "图像质量不足",
    "camera_obstruction": "摄像头遮挡候选",
    "camera_exposure_abnormal": "摄像头曝光异常候选",
    "scene_change_candidate": "场景变化候选",
    "fire_or_smoke": "火焰或烟雾候选",
}

MODEL_SOURCES = {
    "model_a": [
        {
            "title": "3GPP TS 28.552 - 5G performance measurements",
            "url": "https://www.3gpp.org/dynareport/28552.htm",
            "scope": "KPI definition context; not a fault label source",
        }
    ],
    "model_b1": [
        {
            "title": "SpotLight: Accurate, Explainable and Efficient Anomaly Detection for Open RAN",
            "url": "https://www.microsoft.com/en-us/research/publication/spotlight-accurate-explainable-and-efficient-anomaly-detection-for-open-ran/",
            "scope": "model and experiment evidence",
        },
        {
            "title": "SpotLight official dataset repository",
            "url": "https://github.com/netsys-edinburgh/SpotLight",
            "scope": "dataset schema, labels and induced anomaly provenance",
        },
    ],
    "model_b2": [
        {
            "title": "SHIELD official Android jamming-detection repository",
            "url": "https://github.com/jxu96/MLSysOps_Android_JD",
            "scope": "official pretrained model and input contract",
        },
        {
            "title": "SHIELD paper, ARES 2025",
            "url": "https://doi.org/10.1007/978-3-032-00624-0_12",
            "scope": "physical-testbed method provenance",
        },
    ],
}


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def assess_diagnostic_evidence(
    kpi_summary: dict[str, Any] | None,
    vision_summary: dict[str, Any] | None,
    knowledge_entries: list[dict[str, Any]] | None = None,
    event_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del knowledge_entries
    fault_counts = dict((kpi_summary or {}).get("fault_counts", {}))
    vision_faults = list((vision_summary or {}).get("domain_alerts", []))
    quality_flags = list(
        (vision_summary or {}).get("quality", {}).get("quality_flags", [])
    )
    if quality_flags:
        fault_counts["image_quality_low"] = max(
            1, int(fault_counts.get("image_quality_low", 0))
        )
    for fault_type in vision_faults:
        fault_counts[fault_type] = max(1, int(fault_counts.get(fault_type, 0)))

    model_key = str((kpi_summary or {}).get("model_key", ""))
    anomalies = int((kpi_summary or {}).get("fused_anomaly_count", 0))
    rows = max(1, int((kpi_summary or {}).get("rows", 1)))
    total_fault_evidence = max(1, sum(int(value) for value in fault_counts.values()))
    fusion = fuse_evidence(kpi_summary, vision_summary, event_context)
    confidence = float(fusion["joint_evidence_strength"])

    supporting = []
    contradicting = []
    missing = []
    if kpi_summary:
        supporting.append(
            f"{model_key or 'KPI model'} detected {anomalies}/{rows} candidate windows"
        )
    if vision_summary:
        supporting.append(
            f"Visual pipeline produced {len(vision_faults)} domain alert candidates"
        )
    for modality, evidence in fusion["modality_evidence"].items():
        if evidence["available"]:
            supporting.append(
                f"{modality} evidence strength={evidence['raw_strength']:.3f}, "
                f"reliability={evidence['reliability']:.3f}, "
                f"effective={evidence['effective_strength']:.3f}"
            )

    ground_truth_status = "unavailable"
    if kpi_summary and kpi_summary.get("has_ground_truth_labels"):
        ground_truth_status = "partial"
    if not kpi_summary and vision_summary:
        ground_truth_status = "not_applicable"

    if model_key == "model_a":
        missing.extend(["基站告警记录或人工确认", "同小区历史窗口和邻区对照"])
    elif model_key == "model_b1":
        source = (kpi_summary or {}).get("most_likely_source")
        source_status = (kpi_summary or {}).get("most_likely_source_status")
        abstentions = int((kpi_summary or {}).get("source_abstention_count", 0))
        if not source or source == "unknown" or abstentions:
            contradicting.append("来源分类器存在低置信度弃权，不能强制给出根因子系统")
        if source in {"radio", "network"} or source_status == "not_estimable_single_official_run":
            confidence = min(confidence, 0.35)
            contradicting.append("该来源只有一个官方异常运行，缺少独立来源泛化证据")
        missing.extend(["对应时间段的基站告警", "独立实验运行或现场检查结果"])
    elif model_key == "model_b2":
        ground_truth_status = "unavailable"
        contradicting.append("发布数据没有逐窗口真实标签，模型分数不能证明干扰真实发生")
        missing.extend(["独立记录的干扰起止时间", "频谱证据或第二种射频测量"])

    if quality_flags and vision_faults:
        contradicting.append("图像质量告警可能降低视觉候选结论的可靠性")
    correlation = fusion["correlation"]
    if correlation["status"] == "mismatch":
        contradicting.extend(correlation["reasons"])
        missing.append("重新采集同站点、同时间窗的 KPI 与图像")
    elif correlation["status"] == "unknown" and kpi_summary and vision_summary:
        missing.extend(["KPI 与摄像头站点 ID", "KPI 时间窗与图像采集时间"])
    elif correlation["status"] == "partial":
        missing.append("补齐站点或时间字段以完成严格跨模态对齐")
    for conflict in fusion["conflicts"]:
        contradicting.append(
            f"[{conflict['severity']}] {conflict['description']}"
        )

    if not fault_counts or (anomalies == 0 and not vision_faults and not quality_flags):
        status = "insufficient_evidence"
        confidence = 0.0
        missing.append("当前输入未提供足够的故障证据")
    else:
        status = "provisional"

    ordered_faults = sorted(
        fault_counts.items(), key=lambda item: (-int(item[1]), str(item[0]))
    )[:3]
    hypotheses = []
    kpi_effective = float(
        fusion["modality_evidence"]["kpi"]["effective_strength"]
    )
    vision_effective = float(
        fusion["modality_evidence"]["vision"]["effective_strength"]
    )
    vision_types = {*vision_faults, "image_quality_low"}
    for rank, (fault_type, count) in enumerate(ordered_faults, start=1):
        share = int(count) / total_fault_evidence
        source_strength = vision_effective if fault_type in vision_types else kpi_effective
        hypothesis_confidence = max(
            0.01,
            min(
                confidence,
                source_strength * (0.70 + 0.30 * share) - 0.04 * (rank - 1),
            ),
        )
        hypotheses.append(
            {
                "fault_type": str(fault_type),
                "display_name": FAULT_LABELS.get(str(fault_type), str(fault_type)),
                "confidence": round(hypothesis_confidence, 3),
                "supporting_evidence": [f"候选记录数：{int(count)}"],
                "limitations": _unique([*contradicting, *missing])[:4],
            }
        )

    return {
        "diagnostic_status": status,
        "confidence": round(float(confidence), 3),
        "confidence_policy": (
            "site/time-aware reliability-weighted evidence fusion; the legacy "
            "confidence field is not a calibrated real-fault probability"
        ),
        "calibration_status": fusion["calibration_status"],
        "joint_evidence_strength": fusion["joint_evidence_strength"],
        "fusion_method": fusion["fusion_method"],
        "event_context": event_context or {},
        "correlation": fusion["correlation"],
        "modality_evidence": fusion["modality_evidence"],
        "conflicts": fusion["conflicts"],
        "conflict_matrix_version": fusion["policy_version"],
        "ground_truth_status": ground_truth_status,
        "hypotheses": hypotheses,
        "supporting_evidence": _unique(supporting),
        "contradicting_evidence": _unique(contradicting),
        "missing_evidence": _unique(missing),
        "evidence_sources": MODEL_SOURCES.get(model_key, []),
    }
