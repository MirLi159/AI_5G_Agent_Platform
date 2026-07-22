import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.fault_knowledge import entries_for_faults
from src.kpi_analysis import risk_level
from src.schemas import DiagnosisReport


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REPORTS_DIR_OVERRIDE = os.getenv("AI5G_REPORTS_DIR")
REPORTS_DIR = (
    Path(_REPORTS_DIR_OVERRIDE).expanduser()
    if _REPORTS_DIR_OVERRIDE
    else PROJECT_ROOT / "reports"
)
FAULT_LABELS = {
    "weak_coverage": "弱覆盖",
    "interference": "无线干扰",
    "congestion": "网络拥塞",
    "unknown_anomaly": "未知KPI异常",
    "resource_congestion_candidate": "资源拥塞候选",
    "radio_quality_candidate": "无线质量异常候选",
    "energy_anomaly_candidate": "能耗异常候选",
    "data_drift_candidate": "数据漂移候选",
    "data_quality_candidate": "数据质量候选",
    "spotlight_anomaly": "SpotLight试验床异常",
    "spotlight_platform_anomaly": "SpotLight平台异常",
    "spotlight_radio_anomaly": "SpotLight无线异常",
    "spotlight_network_anomaly": "SpotLight网络异常",
    "spotlight_mixed_anomaly": "SpotLight混合异常",
    "jamming": "5G干扰攻击",
    "image_quality_low": "巡检图像质量不足",
    "camera_obstruction": "摄像头疑似遮挡",
    "camera_exposure_abnormal": "摄像头曝光异常",
    "scene_change_candidate": "固定机位场景变化候选",
    "fire_or_smoke": "疑似火焰或烟雾",
}
RISK_LABELS = {"low": "低", "medium": "中", "high": "高", "critical": "严重"}
SOURCE_LABELS = {
    "platform": "平台侧",
    "radio": "无线侧",
    "network": "网络侧",
    "mixed": "混合多子系统",
}
VISION_FLAG_LABELS = {
    "low_resolution": "分辨率不足",
    "too_dark": "画面过暗",
    "too_bright": "画面过亮",
    "low_contrast": "对比度不足",
    "blurry": "画面模糊",
    "excessive_noise": "噪声偏高",
    "strong_color_cast": "明显偏色",
    "possible_obstruction": "疑似遮挡或空白画面",
}
VISION_ALERT_RISK = {
    "camera_obstruction": 65.0,
    "camera_exposure_abnormal": 35.0,
    "scene_change_candidate": 45.0,
    "fire_or_smoke": 100.0,
}


def _split_items(value: str) -> list[str]:
    return [item.strip() for item in value.split("；") if item.strip()]


def _unique(items) -> list[str]:
    return list(dict.fromkeys(items))


def create_report(
    kpi_summary: dict | None,
    vision_summary: dict | None,
    tool_trace: list[str],
    knowledge_entries: list[dict] | None = None,
    evidence_assessment: dict | None = None,
) -> DiagnosisReport:
    fault_types = list(kpi_summary.get("fault_types", [])) if kpi_summary else []
    evidence = []
    risk_score = float(kpi_summary.get("risk_score", 0)) if kpi_summary else 0.0
    assessment = evidence_assessment or {
        "diagnostic_status": "provisional",
        "confidence": 0.0,
        "confidence_policy": "triage heuristic; not a calibrated fault probability",
        "calibration_status": "uncalibrated",
        "joint_evidence_strength": 0.0,
        "fusion_method": "not_available",
        "event_context": {},
        "correlation": {},
        "modality_evidence": {},
        "conflicts": [],
        "conflict_matrix_version": "not_available",
        "ground_truth_status": "unavailable",
        "hypotheses": [],
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "missing_evidence": [],
        "evidence_sources": [],
    }

    if kpi_summary:
        evidence.append(
            f"{kpi_summary.get('model_name', kpi_summary.get('model_key', 'KPI模型'))}"
            f"分析{kpi_summary.get('rows', 0)}条记录，检出"
            f"{kpi_summary.get('fused_anomaly_count', 0)}条，比例"
            f"{float(kpi_summary.get('fused_anomaly_rate', 0.0)):.1%}"
        )
        for fault_type, count in kpi_summary.get("fault_counts", {}).items():
            evidence.append(f"{FAULT_LABELS.get(fault_type, fault_type)}: {count}条")
        likely_source = kpi_summary.get("most_likely_source")
        if likely_source:
            source_counts = kpi_summary.get("likely_source_distribution", {})
            evidence.append(
                "Agent异常来源判断：最可能来自"
                f"{SOURCE_LABELS.get(likely_source, likely_source)}，"
                f"对应{source_counts.get(likely_source, 0)}条异常记录"
            )
        if kpi_summary.get("scientific_note"):
            evidence.append("模型边界: " + kpi_summary["scientific_note"])

    if vision_summary:
        quality_flags = vision_summary["quality"]["quality_flags"]
        quality_score = vision_summary["quality"].get("quality_score")
        quality_status = vision_summary["quality"].get("quality_status")
        if quality_score is not None:
            evidence.append(
                f"OpenCV图像质量评分: {quality_score}/100，状态{quality_status}"
            )
        if quality_flags:
            fault_types.append("image_quality_low")
            risk_score = max(risk_score, 20.0)
            evidence.append(
                "图像质量告警: "
                + "、".join(VISION_FLAG_LABELS.get(flag, flag) for flag in quality_flags)
            )
        if vision_summary.get("yolo_enabled", True):
            evidence.append(
                f"YOLO检测到{vision_summary['detection_count']}个目标，类别: "
                + (", ".join(vision_summary["observed_classes"]) or "无")
            )
        comparison = vision_summary.get("scene_comparison")
        if comparison:
            evidence.append(
                "固定机位对比状态: "
                f"{comparison['status']}，变化像素比例"
                f"{comparison['changed_pixel_ratio']:.1%}"
            )
        for alert in vision_summary.get("domain_alerts", []):
            fault_types.append(alert)
            risk_score = max(risk_score, VISION_ALERT_RISK.get(alert, 20.0))
            if alert == "fire_or_smoke":
                evidence.append("专用视觉模型检测到火焰或烟雾告警")
            elif alert in FAULT_LABELS:
                evidence.append("OpenCV候选告警: " + FAULT_LABELS[alert])

    fault_types = _unique(fault_types)
    evidence.extend(assessment.get("supporting_evidence", []))
    evidence = _unique(evidence)
    knowledge = (
        knowledge_entries
        if knowledge_entries is not None
        else entries_for_faults(fault_types) if fault_types else []
    )
    checks = _unique(
        item
        for entry in knowledge
        for item in _split_items(entry["recommended_checks"])
    )
    actions = _unique(
        item
        for entry in knowledge
        for item in _split_items(entry["recommended_actions"])
    )

    level = risk_level(risk_score)
    parts = []
    if kpi_summary:
        parts.append(
            f"Agent选择{kpi_summary.get('model_key', 'KPI模型')}并完成"
            f"{kpi_summary.get('rows', 0)}条数据分析"
        )
    if vision_summary:
        if vision_summary.get("yolo_enabled", True):
            parts.append("完成OpenCV巡检质检与YOLO目标检测")
        else:
            parts.append("完成OpenCV巡检质检")
    parts.append(f"综合风险等级为{RISK_LABELS[level]}")
    if assessment.get("diagnostic_status") == "insufficient_evidence":
        parts.append("证据不足，暂不输出确定根因")
    elif fault_types:
        parts.append(
            "候选问题为"
            + "、".join(FAULT_LABELS.get(item, item) for item in fault_types)
        )
    else:
        parts.append("未发现明确故障证据")

    return DiagnosisReport(
        report_id=f"DIA-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}",
        created_at=datetime.now().astimezone(),
        risk_score=round(risk_score, 2),
        risk_level=level,
        summary="；".join(parts) + "。",
        fault_types=fault_types,
        evidence=evidence,
        recommended_checks=checks,
        recommended_actions=actions,
        tool_trace=tool_trace,
        diagnostic_status=assessment["diagnostic_status"],
        confidence=assessment["confidence"],
        confidence_policy=assessment["confidence_policy"],
        calibration_status=assessment.get("calibration_status", "uncalibrated"),
        joint_evidence_strength=assessment.get(
            "joint_evidence_strength", assessment["confidence"]
        ),
        fusion_method=assessment.get("fusion_method", "not_available"),
        event_context=assessment.get("event_context", {}),
        correlation=assessment.get("correlation", {}),
        modality_evidence=assessment.get("modality_evidence", {}),
        conflicts=assessment.get("conflicts", []),
        conflict_matrix_version=assessment.get(
            "conflict_matrix_version", "not_available"
        ),
        ground_truth_status=assessment["ground_truth_status"],
        hypotheses=assessment.get("hypotheses", []),
        contradicting_evidence=assessment.get("contradicting_evidence", []),
        missing_evidence=assessment.get("missing_evidence", []),
        evidence_sources=assessment.get("evidence_sources", []),
        kpi_summary=kpi_summary,
        vision_summary=vision_summary,
        knowledge_entries=knowledge,
    )


def save_report(report: DiagnosisReport, directory: Path = REPORTS_DIR) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump(mode="json")
    json_path = directory / f"{report.report_id}.json"
    markdown_path = directory / f"{report.report_id}.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    markdown = [
        f"# {report.report_id}",
        "",
        f"- 时间：{payload['created_at']}",
        f"- 风险：{RISK_LABELS[report.risk_level]} ({report.risk_score})",
        f"- 诊断状态：{report.diagnostic_status}",
        f"- 联合证据强度：{report.joint_evidence_strength:.1%}",
        f"- 校准状态：{report.calibration_status}",
        f"- 融合方法：{report.fusion_method}",
        f"- 对齐状态：{report.correlation.get('status', 'not_available')}",
        f"- 真实标签状态：{report.ground_truth_status}",
        f"- 摘要：{report.summary}",
        "",
        "## 证据",
        *[f"- {item}" for item in report.evidence],
        "",
        "## 候选原因",
        *[
            f"- {item.display_name}：{item.confidence:.1%}"
            for item in report.hypotheses
        ],
        "",
        "## 冲突或限制",
        *[f"- {item}" for item in report.contradicting_evidence],
        *[
            f"- [{item.get('severity', 'unknown')}] {item.get('id')}: "
            f"{item.get('description', '')}"
            for item in report.conflicts
        ],
        "",
        "## 尚缺证据",
        *[f"- {item}" for item in report.missing_evidence],
        "",
        "## 建议检查",
        *[f"- {item}" for item in report.recommended_checks],
        "",
        "## 建议操作",
        *[f"- {item}" for item in report.recommended_actions],
        "",
        "## 证据来源",
        *[
            f"- [{item['title']}]({item['url']})：{item['scope']}"
            for item in report.evidence_sources
        ],
    ]
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}
