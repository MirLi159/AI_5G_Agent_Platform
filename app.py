import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.runtime_limits import configure_low_memory_runtime

configure_low_memory_runtime()

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from src.agent import run_diagnosis
from src.artifact_paths import (
    AUTOENCODER_MODEL_PATH,
    B2_LABEL_AUDIT_PATH,
    B2_SUMMARY_PATH,
    B2_THRESHOLD_SENSITIVITY_PATH,
    BENCHMARK_DAILY_PATH,
    BENCHMARK_HISTORY_PATH,
    BENCHMARK_METRICS_PATH,
    BENCHMARK_MODEL_LABELS,
    BENCHMARK_OVERLAP_PATH,
    BENCHMARK_SUMMARY_PATH,
    FIRE_SMOKE_MODEL_PATH,
    FIRE_SMOKE_TRAINING_PATH,
    MODEL_B2_PATH,
    ROBUST_MODEL_PATH,
)
from src.database import (
    get_diagnosis,
    list_diagnoses,
    list_model_a_reviews,
    save_model_a_review,
)
from src.kpi_analysis import analyze_kpi_file
from src.model_a_evidence_review import (
    EVIDENCE_CLASS_PROFILES_PATH,
    EVIDENCE_EVENTS_PATH,
    EVIDENCE_REPORT_PATH,
    EVIDENCE_ROWS_PATH,
    EVIDENCE_SUMMARY_PATH,
    run_model_a_evidence_review,
)
from src.model_a_validation import (
    DAILY_TREND_PATH,
    DRIFT_PATH,
    FEATURE_LABELS,
    REVIEW_QUEUE_PATH,
    TOP_CELLS_PATH,
    VALIDATION_SUMMARY_PATH,
    run_model_a_validation,
)
from src.model_a_fusion_ablation import (
    METRICS_PATH as FUSION_ABLATION_METRICS_PATH,
    SUMMARY_PATH as FUSION_ABLATION_SUMMARY_PATH,
)
from src.model_a_review import (
    DECISION_LABELS,
    EVALUATION_QUEUE_PATH,
    FAULT_TYPE_LABELS,
    LABEL_EXPORT_PATH,
    LABEL_SOURCE_LABELS,
    MIN_REVIEWS_PER_STRATUM,
    QUEUE_LABELS,
    build_evaluation_queue,
    compute_review_metrics,
    export_model_a_reviews,
    load_review_queues,
    review_from_candidate,
)
from src.model_b1 import (
    ALGORITHM_BENCHMARK_PATH as B1_ALGORITHM_BENCHMARK_PATH,
    ARTIFACT_MANIFEST_PATH as B1_ARTIFACT_MANIFEST_PATH,
    CONFUSION_PATH as B1_CONFUSION_PATH,
    EVENT_METRICS_PATH as B1_EVENT_METRICS_PATH,
    FEATURE_IMPORTANCE_PATH as B1_FEATURE_IMPORTANCE_PATH,
    MODEL_PATH as B1_MODEL_PATH,
    RUN_METRICS_PATH as B1_RUN_METRICS_PATH,
    SCENARIO_METRICS_PATH as B1_SCENARIO_METRICS_PATH,
    SOURCE_CONFUSION_PATH as B1_SOURCE_CONFUSION_PATH,
    SOURCE_METRICS_PATH as B1_SOURCE_METRICS_PATH,
    SUMMARY_PATH as B1_SUMMARY_PATH,
)
from src.model_router import MODEL_LABELS
from src.runtime_resources import nvidia_gpu_status
from src.virtual_5g_adapter import (
    OUTPUT_PATH as VIRTUAL_5G_KPI_PATH,
    SUMMARY_PATH as VIRTUAL_5G_SUMMARY_PATH,
    collect_and_persist as collect_virtual_5g_kpi,
)
from src.virtual_5g_experiments import experiment_status as virtual_5g_experiment_status
from src.virtual_camera_runtime import (
    capture_virtual_camera_snapshot,
    virtual_camera_readiness,
)
from src.vision_inspector import VISION_PIPELINE_VERSION, VisionInspector, decode_image
from src.vision_validation import REPORT_PATH as VISION_VALIDATION_REPORT_PATH
from src.furg_external_validation import SUMMARY_PATH as FURG_VALIDATION_SUMMARY_PATH


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "external" / "yolo_demo" / "bus.jpg"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
REAL_SAMPLES = {
    "商用现网 Dataset 03": PROJECT_ROOT
    / "data"
    / "processed"
    / "live_pm_ui_sample.csv",
    "SpotLight 物理试验床": PROJECT_ROOT
    / "data"
    / "processed"
    / "spotlight_ui_sample.csv",
    "SHIELD 5G 干扰试验": PROJECT_ROOT
    / "data"
    / "processed"
    / "shield_ui_sample.csv",
}
MODEL_FILES = {
    "模型 A": PROJECT_ROOT / "models" / "model_a_live_pm.joblib",
    "A 统计基线": ROBUST_MODEL_PATH,
    "A 自编码器": AUTOENCODER_MODEL_PATH,
    "模型 B1": B1_MODEL_PATH,
    "模型 B2": MODEL_B2_PATH,
    "烟火专用 YOLO": FIRE_SMOKE_MODEL_PATH,
}
CORE_MODEL_FILES = tuple(
    path for name, path in MODEL_FILES.items() if name != "烟火专用 YOLO"
)

FAULT_LABELS = {
    "weak_coverage": "弱覆盖",
    "interference": "无线干扰",
    "congestion": "网络拥塞",
    "unknown_anomaly": "未知异常",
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
    "image_quality_low": "图像质量不足",
    "camera_obstruction": "摄像头疑似遮挡",
    "camera_exposure_abnormal": "摄像头曝光异常",
    "scene_change_candidate": "固定机位场景变化候选",
    "fire_or_smoke": "疑似火焰或烟雾",
}
RISK_LABELS = {
    "low": "低",
    "medium": "中",
    "high": "高",
    "critical": "严重",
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
VISION_STATUS_LABELS = {"good": "良好", "warning": "需关注", "poor": "不合格"}
SCENE_STATUS_LABELS = {
    "stable": "场景稳定",
    "change_detected": "检测到结构变化",
    "illumination_change": "主要为光照变化",
}


st.set_page_config(page_title="AI_5G 智能运维控制台", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1440px;}
    div[data-testid="stMetric"] {border: 1px solid #dfe3e7; border-radius: 6px; padding: 12px; background: #ffffff;}
    div[data-testid="stMetricLabel"] {font-size: 0.86rem;}
    h1 {font-size: 1.8rem !important;}
    h2 {font-size: 1.25rem !important;}
    h3 {font-size: 1.05rem !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


def persist_upload(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower()
    path = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    path.write_bytes(uploaded_file.getbuffer())
    return path


@st.cache_resource
def get_vision_inspector(
    pipeline_version: str = VISION_PIPELINE_VERSION,
) -> VisionInspector:
    del pipeline_version
    return VisionInspector()


def fault_name(value: str) -> str:
    return FAULT_LABELS.get(value, value)


def render_fault_chart(fault_counts: dict, *, key: str) -> None:
    if not fault_counts:
        st.info("未检出异常记录。")
        return
    chart_data = pd.DataFrame(
        {
            "故障类型": [fault_name(name) for name in fault_counts],
            "数量": list(fault_counts.values()),
        }
    )
    figure = px.bar(
        chart_data,
        x="故障类型",
        y="数量",
        color="故障类型",
        color_discrete_sequence=[
            "#C94F3D",
            "#24735C",
            "#C58B1D",
            "#466A8F",
            "#745A84",
        ],
    )
    figure.update_layout(
        showlegend=False,
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(figure, width="stretch", key=key)


def render_report(state: dict) -> None:
    report = state["report"]
    payload = report.model_dump(mode="json")
    kpi = report.kpi_summary or {}
    vision = report.vision_summary or {}

    st.subheader("诊断结果")
    columns = st.columns(5)
    columns[0].metric("综合风险分", f"{report.risk_score:.1f}")
    columns[1].metric("风险等级", RISK_LABELS[report.risk_level])
    columns[2].metric("联合证据强度", f"{report.joint_evidence_strength:.0%}")
    columns[3].metric("模型异常", kpi.get("fused_anomaly_count", 0))
    columns[4].metric("视觉目标", vision.get("detection_count", 0))
    st.write(report.summary)
    if report.diagnostic_status == "insufficient_evidence":
        st.warning("当前证据不足，Agent 已停止给出确定根因。")
    elif report.diagnostic_status == "provisional":
        st.info("当前结论为候选诊断，需要结合缺失证据进一步确认。")

    left, right = st.columns([1.05, 0.95])
    with left:
        st.subheader("异常分布")
        render_fault_chart(
            kpi.get("fault_counts", {}),
            key=f"diagnosis_fault_chart_{report.report_id}",
        )
    with right:
        annotated_path = state.get("annotated_image_path")
        if annotated_path and Path(annotated_path).exists():
            st.subheader("视觉证据")
            st.image(annotated_path, width="stretch")
        else:
            st.subheader("证据摘要")
            for item in report.evidence:
                st.write(f"- {item}")

    evidence_tab, fusion_tab, hypothesis_tab, checks_tab, actions_tab, source_tab = st.tabs(
        ["诊断证据", "融合审计", "候选与边界", "建议检查", "处理建议", "证据来源"]
    )
    with evidence_tab:
        for item in report.evidence:
            st.write(f"- {item}")
    with fusion_tab:
        fusion_columns = st.columns(3)
        fusion_columns[0].metric(
            "关联状态", report.correlation.get("status", "无数据")
        )
        fusion_columns[1].metric("融合策略", report.fusion_method)
        fusion_columns[2].metric("冲突规则", len(report.conflicts))
        if report.modality_evidence:
            rows = []
            for modality, item in report.modality_evidence.items():
                rows.append(
                    {
                        "模态": modality,
                        "原始强度": item.get("raw_strength", 0.0),
                        "可靠性": item.get("reliability", 0.0),
                        "有效强度": item.get("effective_strength", 0.0),
                        "校准状态": item.get("calibration_status", "无数据"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        for item in report.conflicts:
            st.warning(
                f"[{item.get('severity', 'unknown')}] "
                f"{item.get('description', item.get('id', ''))}"
            )
        with st.expander("事件关联记录"):
            st.json(
                {
                    "event_context": report.event_context,
                    "correlation": report.correlation,
                    "conflict_matrix_version": report.conflict_matrix_version,
                }
            )
    with hypothesis_tab:
        if report.hypotheses:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "候选原因": item.display_name,
                            "置信度": item.confidence,
                            "支持证据": "；".join(item.supporting_evidence),
                        }
                        for item in report.hypotheses
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        for item in report.contradicting_evidence:
            st.warning(item)
        for item in report.missing_evidence:
            st.write(f"待补证据：{item}")
    with checks_tab:
        for item in report.recommended_checks:
            st.write(f"- {item}")
    with actions_tab:
        for item in report.recommended_actions:
            st.write(f"- {item}")
    with source_tab:
        st.caption(report.confidence_policy)
        for item in report.evidence_sources:
            st.markdown(f"[{item['title']}]({item['url']})：{item['scope']}")

    st.download_button(
        "导出 JSON 报告",
        json.dumps(payload, ensure_ascii=False, indent=2),
        file_name=f"{report.report_id}.json",
        mime="application/json",
    )


def selected_sample(label: str) -> Path | None:
    path = REAL_SAMPLES[label]
    if not path.exists():
        st.error(f"真实数据样例尚未生成：{path.name}")
        return None
    return path


@st.cache_data
def load_model_a_monitor_data() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = json.loads(VALIDATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    daily = pd.read_csv(DAILY_TREND_PATH)
    drift = pd.read_csv(DRIFT_PATH)
    cells = pd.read_csv(TOP_CELLS_PATH)
    review = pd.read_csv(REVIEW_QUEUE_PATH)
    return summary, daily, drift, cells, review


@st.cache_data
def load_model_a_review_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_review_queues()


@st.cache_data
def load_model_a_benchmark_data() -> tuple[
    dict,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    summary = json.loads(BENCHMARK_SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = pd.read_csv(BENCHMARK_METRICS_PATH)
    overlap = pd.read_csv(BENCHMARK_OVERLAP_PATH)
    daily = pd.read_csv(BENCHMARK_DAILY_PATH)
    history = pd.read_csv(BENCHMARK_HISTORY_PATH)
    return summary, metrics, overlap, daily, history


@st.cache_data
def load_model_a_fusion_ablation_data() -> tuple[dict, pd.DataFrame]:
    summary = json.loads(FUSION_ABLATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = pd.read_csv(FUSION_ABLATION_METRICS_PATH)
    return summary, metrics


@st.cache_data
def load_vision_validation_data() -> tuple[dict, dict | None]:
    readiness = json.loads(VISION_VALIDATION_REPORT_PATH.read_text(encoding="utf-8"))
    furg = (
        json.loads(FURG_VALIDATION_SUMMARY_PATH.read_text(encoding="utf-8"))
        if FURG_VALIDATION_SUMMARY_PATH.exists()
        else None
    )
    return readiness, furg


@st.cache_data
def load_model_a_benchmark_review_metrics(
    review_signature: tuple[tuple[str, str, str], ...],
) -> tuple[dict, pd.DataFrame]:
    del review_signature
    from src.model_a_benchmark import evaluate_benchmark_reviews

    return evaluate_benchmark_reviews()


@st.cache_data
def load_model_a_evidence_data() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    summary = json.loads(EVIDENCE_SUMMARY_PATH.read_text(encoding="utf-8"))
    profiles = pd.read_csv(EVIDENCE_CLASS_PROFILES_PATH)
    events = pd.read_csv(
        EVIDENCE_EVENTS_PATH,
        parse_dates=["event_start", "event_end"],
    )
    return summary, profiles, events


@st.cache_data
def load_model_b1_evaluation_data() -> tuple[
    dict,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
    dict,
]:
    summary = json.loads(B1_SUMMARY_PATH.read_text(encoding="utf-8"))
    scenario_metrics = pd.read_csv(B1_SCENARIO_METRICS_PATH)
    confusion = pd.read_csv(B1_CONFUSION_PATH)
    importance = pd.read_csv(B1_FEATURE_IMPORTANCE_PATH)
    source_metrics = pd.read_csv(B1_SOURCE_METRICS_PATH)
    source_confusion = pd.read_csv(B1_SOURCE_CONFUSION_PATH)
    algorithm_benchmark = pd.read_csv(B1_ALGORITHM_BENCHMARK_PATH)
    run_metrics = pd.read_csv(B1_RUN_METRICS_PATH)
    event_metrics = json.loads(B1_EVENT_METRICS_PATH.read_text(encoding="utf-8"))
    artifact_manifest = json.loads(
        B1_ARTIFACT_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    return (
        summary,
        scenario_metrics,
        confusion,
        importance,
        source_metrics,
        source_confusion,
        algorithm_benchmark,
        run_metrics,
        event_metrics,
        artifact_manifest,
    )


@st.cache_data
def load_model_b2_evaluation_data() -> tuple[dict, dict, pd.DataFrame]:
    summary = json.loads(B2_SUMMARY_PATH.read_text(encoding="utf-8"))
    audit = json.loads(B2_LABEL_AUDIT_PATH.read_text(encoding="utf-8"))
    sensitivity = pd.read_csv(B2_THRESHOLD_SENSITIVITY_PATH)
    return summary, audit, sensitivity


st.title("AI_5G 智能运维控制台")
st.caption("5G KPI、摄像头巡检、证据审查与告警历史的本地只读分析工作台")

with st.sidebar:
    st.subheader("运行状态")
    gpu_status = nvidia_gpu_status()
    st.write("GPU：" + str(gpu_status.get("device") or "未检测到 NVIDIA GPU"))
    for name, path in MODEL_FILES.items():
        st.write(f"{name}：" + ("就绪" if path.exists() else "待训练"))
    st.write(f"视觉管线：OpenCV {VISION_PIPELINE_VERSION} + YOLO11n")
    st.write("Agent：LangGraph")

(
    diagnosis_tab,
    kpi_tab,
    monitor_tab,
    evidence_tab,
    human_review_tab,
    b1_tab,
    b2_tab,
    vision_tab,
    integration_tab,
    history_tab,
) = st.tabs(
    [
        "综合诊断",
        "KPI 分析",
        "模型监控",
        "自动证据审查",
        "人工复核",
        "模型 B1 评估",
        "模型 B2 验证",
        "视觉巡检",
        "设备接入",
        "历史报告",
    ]
)

with diagnosis_tab:
    source_left, source_right = st.columns(2)
    with source_left:
        kpi_mode = st.segmented_control(
            "KPI 来源",
            ["真实数据样例", "上传 CSV", "不使用 KPI"],
            default="真实数据样例",
            key="diag_kpi_mode",
        )
        sample_name = None
        uploaded_kpi = None
        if kpi_mode == "真实数据样例":
            sample_name = st.selectbox(
                "数据集", list(REAL_SAMPLES), key="diag_sample_name"
            )
        elif kpi_mode == "上传 CSV":
            uploaded_kpi = st.file_uploader(
                "KPI CSV", type=["csv"], key="diag_kpi_upload"
            )
    with source_right:
        use_sample_image = st.toggle("使用 YOLO 官方示例图", value=False)
        uploaded_image = st.file_uploader(
            "巡检图片",
            type=["jpg", "jpeg", "png"],
            disabled=use_sample_image,
            key="diag_image_upload",
        )

    with st.expander("事件关联信息", expanded=False):
        metadata_columns = st.columns(2)
        kpi_site_id = metadata_columns[0].text_input(
            "KPI 站点 ID", key="diag_kpi_site_id"
        )
        camera_site_id = metadata_columns[1].text_input(
            "摄像头站点 ID", key="diag_camera_site_id"
        )
        kpi_window_start = metadata_columns[0].text_input(
            "KPI 窗口开始时间", key="diag_kpi_window_start"
        )
        kpi_window_end = metadata_columns[0].text_input(
            "KPI 窗口结束时间", key="diag_kpi_window_end"
        )
        image_captured_at = metadata_columns[1].text_input(
            "图像采集时间", key="diag_image_captured_at"
        )
        max_time_gap = metadata_columns[1].number_input(
            "允许时间误差（秒）",
            min_value=0,
            max_value=3600,
            value=300,
            step=30,
            key="diag_max_time_gap",
        )

    if st.button("运行综合诊断", type="primary", width="stretch"):
        if kpi_mode == "真实数据样例" and sample_name:
            kpi_path = selected_sample(sample_name)
        elif kpi_mode == "上传 CSV" and uploaded_kpi:
            kpi_path = persist_upload(uploaded_kpi)
        else:
            kpi_path = None
        if use_sample_image:
            image_path = SAMPLE_IMAGE
        elif uploaded_image:
            image_path = persist_upload(uploaded_image)
        else:
            image_path = None
        if kpi_path is None and image_path is None:
            st.error("请选择 KPI CSV 或巡检图片。")
        else:
            with st.spinner("正在运行多模态诊断 Agent..."):
                try:
                    event_context = {
                        "kpi": {
                            key: value
                            for key, value in {
                                "site_id": kpi_site_id,
                                "window_start": kpi_window_start,
                                "window_end": kpi_window_end,
                            }.items()
                            if value
                        },
                        "vision": {
                            key: value
                            for key, value in {
                                "site_id": camera_site_id,
                                "captured_at": image_captured_at,
                            }.items()
                            if value
                        },
                        "max_time_gap_seconds": float(max_time_gap),
                    }
                    st.session_state["diagnosis_state"] = run_diagnosis(
                        kpi_path, image_path, event_context=event_context
                    )
                except Exception as error:
                    st.error(f"诊断失败：{error}")
    if "diagnosis_state" in st.session_state:
        render_report(st.session_state["diagnosis_state"])

with kpi_tab:
    kpi_mode = st.segmented_control(
        "KPI 来源",
        ["真实数据样例", "上传 CSV"],
        default="真实数据样例",
        key="kpi_mode",
    )
    sample_name = None
    kpi_upload = None
    if kpi_mode == "真实数据样例":
        sample_name = st.selectbox("数据集", list(REAL_SAMPLES), key="kpi_sample_name")
    else:
        kpi_upload = st.file_uploader("KPI CSV", type=["csv"], key="kpi_only_upload")

    if st.button("运行 KPI 分析", width="stretch"):
        if kpi_mode == "真实数据样例" and sample_name:
            path = selected_sample(sample_name)
        elif kpi_upload:
            path = persist_upload(kpi_upload)
        else:
            path = None
        if path is None:
            st.error("请选择 KPI CSV。")
        else:
            try:
                st.session_state["kpi_analysis"] = analyze_kpi_file(path)
            except Exception as error:
                st.error(f"KPI 分析失败：{error}")
    if "kpi_analysis" in st.session_state:
        summary, result = st.session_state["kpi_analysis"]
        metrics = st.columns(4)
        metrics[0].metric("路由模型", summary["model_key"].upper())
        metrics[1].metric("数据行数", summary["rows"])
        metrics[2].metric("模型异常", summary["ml_anomaly_count"])
        metrics[3].metric("异常率", f"{summary['ml_anomaly_rate']:.1%}")
        st.caption(MODEL_LABELS.get(summary["model_key"], summary["model_name"]))
        render_fault_chart(
            summary["fault_counts"],
            key=f"kpi_fault_chart_{summary['model_key']}",
        )
        st.subheader("高分记录")
        display_columns = [
            name
            for name in [
                "timestamp",
                "base_station",
                "sector",
                "label",
                "predicted_fault_type",
                "ml_anomaly_score",
                "ml_is_anomaly",
            ]
            if name in result.columns
        ]
        st.dataframe(
            result.nlargest(20, "ml_anomaly_score")[display_columns],
            width="stretch",
            hide_index=True,
        )
        if summary.get("scientific_note"):
            st.caption(summary["scientific_note"])

with monitor_tab:
    if st.button("重新计算模型 A 验证分析", width="stretch"):
        try:
            with st.spinner("正在计算漂移、异常趋势和复核队列..."):
                run_model_a_validation()
                st.cache_data.clear()
            st.success("模型 A 验证分析已更新。")
        except Exception as error:
            st.error(f"模型 A 验证分析失败：{error}")

    if not VALIDATION_SUMMARY_PATH.exists():
        st.info("模型 A 验证报告尚未生成。")
    else:
        try:
            validation, daily, drift, cells, review = load_model_a_monitor_data()
            test_drift_counts = validation["drift"]["counts_by_split"]["test"]
            metrics = st.columns(4)
            metrics[0].metric(
                "全量异常候选", validation["aggregation"]["total_anomalies"]
            )
            metrics[1].metric(
                "测试段异常率", f"{validation['drift']['test_anomaly_rate']:.2%}"
            )
            metrics[2].metric(
                "显著漂移特征", test_drift_counts.get("significant", 0)
            )
            metrics[3].metric("待复核记录", validation["review_queue"]["rows"])
            st.caption(validation["scientific_boundary"])

            trend_tab, drift_tab, cell_tab, review_tab, benchmark_tab = st.tabs(
                ["异常趋势", "特征漂移", "异常小区", "复核队列", "基线对比"]
            )
            with trend_tab:
                daily["date"] = pd.to_datetime(daily["date"])
                daily["数据区间"] = daily["split"].map(
                    {"train": "训练集", "validation": "验证集", "test": "测试集"}
                )
                trend_figure = px.line(
                    daily.sort_values("date"),
                    x="date",
                    y="anomaly_rate",
                    color="数据区间",
                    markers=True,
                    labels={"date": "日期", "anomaly_rate": "异常率"},
                    color_discrete_map={
                        "训练集": "#466A8F",
                        "验证集": "#C58B1D",
                        "测试集": "#C94F3D",
                    },
                )
                trend_figure.update_layout(
                    height=390, margin=dict(l=10, r=10, t=20, b=10)
                )
                trend_figure.update_yaxes(tickformat=".1%")
                st.plotly_chart(
                    trend_figure,
                    width="stretch",
                    key="model_a_daily_anomaly_trend",
                )

            with drift_tab:
                selected_split = st.segmented_control(
                    "对比区间",
                    ["验证集", "测试集"],
                    default="测试集",
                    key="model_a_drift_split",
                )
                split_key = "validation" if selected_split == "验证集" else "test"
                drift_view = drift.loc[
                    drift["comparison_split"] == split_key
                ].sort_values("psi", ascending=True)
                drift_view["漂移等级"] = drift_view["drift_level"].map(
                    {
                        "stable": "稳定",
                        "moderate": "中度",
                        "significant": "显著",
                        "insufficient_data": "数据不足",
                    }
                )
                drift_figure = px.bar(
                    drift_view,
                    x="psi",
                    y="feature_label",
                    orientation="h",
                    color="漂移等级",
                    labels={"psi": "PSI", "feature_label": "KPI"},
                    color_discrete_map={
                        "稳定": "#24735C",
                        "中度": "#C58B1D",
                        "显著": "#C94F3D",
                        "数据不足": "#777777",
                    },
                )
                drift_figure.add_vline(x=0.10, line_dash="dot", line_color="#C58B1D")
                drift_figure.add_vline(x=0.25, line_dash="dot", line_color="#C94F3D")
                drift_figure.update_layout(
                    height=520, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    drift_figure,
                    width="stretch",
                    key="model_a_feature_drift",
                )
                st.dataframe(
                    drift_view[
                        [
                            "feature_label",
                            "psi",
                            "漂移等级",
                            "ks_statistic",
                            "train_median",
                            "comparison_median",
                            "missing_rate_delta",
                        ]
                    ].sort_values("psi", ascending=False),
                    width="stretch",
                    hide_index=True,
                )

            with cell_tab:
                cell_view = cells.head(15).sort_values("anomaly_rate")
                cell_figure = px.bar(
                    cell_view,
                    x="anomaly_rate",
                    y="base_station_sector",
                    orientation="h",
                    color="anomalies",
                    labels={
                        "anomaly_rate": "异常率",
                        "base_station_sector": "基站|扇区",
                        "anomalies": "异常数",
                    },
                    color_continuous_scale="YlOrRd",
                )
                cell_figure.update_layout(
                    height=470, margin=dict(l=10, r=10, t=20, b=10)
                )
                cell_figure.update_xaxes(tickformat=".0%")
                st.plotly_chart(
                    cell_figure,
                    width="stretch",
                    key="model_a_top_cells",
                )

            with review_tab:
                review_columns = [
                    "review_priority_score",
                    "base_station",
                    "sector",
                    "timestamp",
                    "candidate_label",
                    "ml_anomaly_score",
                    "cell_anomaly_rate",
                    "explanation",
                    "review_status",
                ]
                st.dataframe(
                    review[review_columns], width="stretch", hide_index=True
                )
                st.download_button(
                    "导出复核清单 CSV",
                    review.to_csv(index=False).encode("utf-8-sig"),
                    file_name="model_a_review_queue.csv",
                    mime="text/csv",
                )

            with benchmark_tab:
                if st.button(
                    "重新运行三模型对比实验",
                    width="stretch",
                    key="run_model_a_benchmark",
                ):
                    try:
                        with st.spinner(
                            "正在训练三个模型并流式扫描 221 万行真实 KPI，约需 2 分钟..."
                        ):
                            from src.model_a_benchmark import train_model_a_benchmark

                            train_model_a_benchmark()
                            st.cache_data.clear()
                        st.success("三模型对比实验已更新。")
                        st.rerun()
                    except Exception as error:
                        st.error(f"三模型对比实验失败：{error}")

                benchmark_files = [
                    BENCHMARK_SUMMARY_PATH,
                    BENCHMARK_METRICS_PATH,
                    BENCHMARK_OVERLAP_PATH,
                    BENCHMARK_DAILY_PATH,
                    BENCHMARK_HISTORY_PATH,
                    ROBUST_MODEL_PATH,
                    AUTOENCODER_MODEL_PATH,
                ]
                if not all(path.exists() for path in benchmark_files):
                    st.info("三模型对比报告尚未生成，请先运行对比实验。")
                else:
                    (
                        benchmark,
                        benchmark_metrics,
                        overlap,
                        benchmark_daily,
                        training_history,
                    ) = load_model_a_benchmark_data()
                    benchmark_summary = st.columns(4)
                    benchmark_summary[0].metric(
                        "真实 KPI 行数", f"{benchmark['rows']:,}"
                    )
                    benchmark_summary[1].metric("参与模型", len(benchmark_metrics))
                    benchmark_summary[2].metric(
                        "三模型共同候选",
                        f"{benchmark['triple_anomaly_intersection']:,}",
                    )
                    benchmark_summary[3].metric(
                        "自编码器设备",
                        str(benchmark["resources"]["autoencoder_device"]).upper(),
                    )
                    st.caption(
                        "公平条件：同一份商业现网 KPI、同一 70/15/15 时间切分；"
                        "每个模型只用训练时间段分数的第 98 百分位设阈值。"
                    )

                    behavior_tab, overlap_tab, efficiency_tab, labels_tab = st.tabs(
                        ["异常行为", "候选重合", "运行效率", "真实标签评估"]
                    )
                    model_colors = {
                        "Isolation Forest": "#466A8F",
                        "Robust Z-score": "#C58B1D",
                        "Autoencoder": "#24735C",
                    }

                    with behavior_tab:
                        rate_names = {
                            "train_anomaly_rate": "训练集",
                            "validation_anomaly_rate": "验证集",
                            "test_anomaly_rate": "测试集",
                        }
                        rate_view = benchmark_metrics.melt(
                            id_vars=["model_key", "model_name"],
                            value_vars=list(rate_names),
                            var_name="split_key",
                            value_name="split_anomaly_rate",
                        )
                        rate_view["数据区间"] = rate_view["split_key"].map(rate_names)
                        rate_figure = px.bar(
                            rate_view,
                            x="model_name",
                            y="split_anomaly_rate",
                            color="数据区间",
                            barmode="group",
                            labels={
                                "model_name": "模型",
                                "split_anomaly_rate": "异常候选率",
                            },
                            color_discrete_map={
                                "训练集": "#6B7C8F",
                                "验证集": "#C58B1D",
                                "测试集": "#C94F3D",
                            },
                        )
                        rate_figure.update_layout(
                            height=390, margin=dict(l=10, r=10, t=20, b=10)
                        )
                        rate_figure.update_yaxes(tickformat=".1%")
                        st.plotly_chart(
                            rate_figure,
                            width="stretch",
                            key="model_a_benchmark_anomaly_rates",
                        )

                        metrics_view = benchmark_metrics[
                            [
                                "model_name",
                                "anomalies",
                                "anomaly_rate",
                                "test_minus_train_rate",
                                "daily_rate_std",
                            ]
                        ].copy()
                        metrics_view.columns = [
                            "模型",
                            "全量异常候选",
                            "全量异常率",
                            "测试-训练异常率",
                            "每日异常率标准差",
                        ]
                        st.dataframe(
                            metrics_view.style.format(
                                {
                                    "全量异常率": "{:.2%}",
                                    "测试-训练异常率": "{:.2%}",
                                    "每日异常率标准差": "{:.2%}",
                                }
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                        benchmark_daily["date"] = pd.to_datetime(
                            benchmark_daily["date"]
                        )
                        benchmark_daily["数据区间"] = benchmark_daily["split"].map(
                            {"train": "训练集", "validation": "验证集", "test": "测试集"}
                        )
                        daily_figure = px.line(
                            benchmark_daily.sort_values("date"),
                            x="date",
                            y="anomaly_rate",
                            color="model_name",
                            line_dash="数据区间",
                            labels={
                                "date": "日期",
                                "anomaly_rate": "每日异常候选率",
                                "model_name": "模型",
                            },
                            color_discrete_map=model_colors,
                        )
                        daily_figure.update_layout(
                            height=430, margin=dict(l=10, r=10, t=30, b=10)
                        )
                        daily_figure.update_yaxes(tickformat=".1%")
                        st.plotly_chart(
                            daily_figure,
                            width="stretch",
                            key="model_a_benchmark_daily_rates",
                        )
                        st.caption(
                            "Autoencoder 的测试-训练变化和每日波动最小，说明本次实验中"
                            "行为更稳定；这不代表它更准确。"
                        )

                        if (
                            FUSION_ABLATION_SUMMARY_PATH.exists()
                            and FUSION_ABLATION_METRICS_PATH.exists()
                        ):
                            st.divider()
                            st.subheader("三模型完整融合消融")
                            fusion_summary, fusion_metrics = (
                                load_model_a_fusion_ablation_data()
                            )
                            selected = fusion_summary["selected_operating_views"]
                            fusion_cards = st.columns(4)
                            fusion_cards[0].metric(
                                "实验方法",
                                fusion_summary["method_count"],
                            )
                            fusion_cards[1].metric(
                                "任一模型候选",
                                f"{int(fusion_metrics.loc[fusion_metrics['method_key'].eq('vote_any_1_of_3'), 'anomalies'].iloc[0]):,}",
                            )
                            fusion_cards[2].metric(
                                "2/3 共识候选",
                                f"{selected['consensus_review_queue']['candidates']:,}",
                            )
                            fusion_cards[3].metric(
                                "三模型一致候选",
                                f"{selected['strict_consensus_queue']['candidates']:,}",
                            )
                            fusion_view = fusion_metrics[
                                [
                                    "method_key",
                                    "family",
                                    "anomalies",
                                    "anomaly_rate",
                                    "test_minus_train_rate",
                                    "daily_rate_std",
                                    "candidate_reduction_vs_any",
                                    "two_plus_support_rate",
                                ]
                            ].copy()
                            fusion_view.columns = [
                                "方法",
                                "方法族",
                                "候选数",
                                "候选率",
                                "测试-训练漂移",
                                "日波动",
                                "相对任一模型减量",
                                "至少两模型支持率",
                            ]
                            st.dataframe(
                                fusion_view.style.format(
                                    {
                                        "候选率": "{:.2%}",
                                        "测试-训练漂移": "{:+.2%}",
                                        "日波动": "{:.2%}",
                                        "相对任一模型减量": "{:.2%}",
                                        "至少两模型支持率": "{:.2%}",
                                    }
                                ),
                                width="stretch",
                                hide_index=True,
                            )
                            st.caption(
                                "融合阈值只使用时间靠前的训练段确定。商用 KPI 无故障真值，"
                                "因此该消融用于选择复核队列规模与稳定性，不报告或暗示 Accuracy/F1。"
                            )

                    with overlap_tab:
                        overlap_view = overlap.copy()
                        overlap_view["模型组合"] = overlap_view.apply(
                            lambda row: (
                                f"{BENCHMARK_MODEL_LABELS[row['model_a']]} × "
                                f"{BENCHMARK_MODEL_LABELS[row['model_b']]}"
                            ),
                            axis=1,
                        )
                        overlap_view["候选范围"] = overlap_view["scope"].map(
                            {
                                "all_flagged_candidates": "全部异常候选",
                                "top_score_candidates": "各模型 Top 1000",
                            }
                        )
                        overlap_figure = px.bar(
                            overlap_view,
                            x="模型组合",
                            y="jaccard",
                            color="候选范围",
                            barmode="group",
                            labels={"jaccard": "Jaccard 重合度"},
                            color_discrete_map={
                                "全部异常候选": "#466A8F",
                                "各模型 Top 1000": "#C58B1D",
                            },
                        )
                        overlap_figure.update_layout(
                            height=390, margin=dict(l=10, r=10, t=20, b=10)
                        )
                        overlap_figure.update_yaxes(tickformat=".0%", range=[0, 0.5])
                        st.plotly_chart(
                            overlap_figure,
                            width="stretch",
                            key="model_a_benchmark_overlap",
                        )

                        overlap_table = overlap_view[
                            [
                                "候选范围",
                                "模型组合",
                                "intersection",
                                "union",
                                "jaccard",
                            ]
                        ].copy()
                        overlap_table.columns = [
                            "候选范围",
                            "模型组合",
                            "交集数",
                            "并集数",
                            "Jaccard",
                        ]
                        st.dataframe(
                            overlap_table.style.format({"Jaccard": "{:.2%}"}),
                            width="stretch",
                            hide_index=True,
                        )
                        st.caption(
                            "Top 1000 重合度明显偏低，说明三种算法优先关注的异常形态不同；"
                            "共同候选适合优先复核，独有候选适合补充覆盖。"
                        )

                    with efficiency_tab:
                        time_view = benchmark_metrics[
                            ["model_name", "training_seconds", "scoring_seconds"]
                        ].melt(
                            id_vars="model_name",
                            var_name="stage",
                            value_name="seconds",
                        )
                        time_view["阶段"] = time_view["stage"].map(
                            {
                                "training_seconds": "训练",
                                "scoring_seconds": "全量推理",
                            }
                        )
                        time_figure = px.bar(
                            time_view,
                            x="model_name",
                            y="seconds",
                            color="阶段",
                            barmode="group",
                            log_y=True,
                            labels={"model_name": "模型", "seconds": "耗时（秒，对数轴）"},
                            color_discrete_map={"训练": "#466A8F", "全量推理": "#24735C"},
                        )
                        time_figure.update_layout(
                            height=390, margin=dict(l=10, r=10, t=20, b=10)
                        )
                        st.plotly_chart(
                            time_figure,
                            width="stretch",
                            key="model_a_benchmark_runtime",
                        )

                        resource_view = benchmark_metrics[
                            [
                                "model_name",
                                "training_seconds",
                                "scoring_seconds",
                                "training_peak_rss_delta_mb",
                                "peak_gpu_memory_mb",
                                "artifact_size_mb",
                            ]
                        ].copy()
                        resource_view.columns = [
                            "模型",
                            "训练秒数",
                            "全量推理秒数",
                            "训练内存增量 MB",
                            "GPU 峰值 MB",
                            "模型文件 MB",
                        ]
                        st.dataframe(
                            resource_view.style.format(
                                {
                                    "训练秒数": "{:.2f}",
                                    "全量推理秒数": "{:.2f}",
                                    "训练内存增量 MB": "{:.2f}",
                                    "GPU 峰值 MB": "{:.2f}",
                                    "模型文件 MB": "{:.4f}",
                                }
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                        loss_view = training_history.melt(
                            id_vars="epoch",
                            value_vars=["train_loss", "validation_loss"],
                            var_name="loss_type",
                            value_name="loss",
                        )
                        loss_view["曲线"] = loss_view["loss_type"].map(
                            {"train_loss": "训练损失", "validation_loss": "内部验证损失"}
                        )
                        loss_figure = px.line(
                            loss_view,
                            x="epoch",
                            y="loss",
                            color="曲线",
                            markers=True,
                            labels={"epoch": "Epoch", "loss": "重构误差"},
                            color_discrete_map={
                                "训练损失": "#466A8F",
                                "内部验证损失": "#C58B1D",
                            },
                        )
                        loss_figure.update_layout(
                            height=390, margin=dict(l=10, r=10, t=30, b=10)
                        )
                        st.plotly_chart(
                            loss_figure,
                            width="stretch",
                            key="model_a_autoencoder_loss",
                        )

                    with labels_tab:
                        reviews = list_model_a_reviews()
                        review_signature = tuple(
                            sorted(
                                (
                                    str(row.get("candidate_id", "")),
                                    str(row.get("updated_at", "")),
                                    str(row.get("ground_truth_label", "")),
                                )
                                for row in reviews
                            )
                        )
                        label_status, label_metrics = (
                            load_model_a_benchmark_review_metrics(review_signature)
                        )
                        label_counts = label_status[
                            "reviewed_by_isolation_forest_prediction"
                        ]
                        label_summary = st.columns(3)
                        label_summary[0].metric(
                            "IF 正常层已复核", label_counts.get(0, 0)
                        )
                        label_summary[1].metric(
                            "IF 异常层已复核", label_counts.get(1, 0)
                        )
                        label_summary[2].metric(
                            "每层最低要求", label_status["minimum_per_stratum"]
                        )
                        if label_status["metrics_available"]:
                            available_metrics = label_metrics[
                                ["model_name", "precision", "recall", "f1", "accuracy"]
                            ].copy()
                            available_metrics.columns = [
                                "模型",
                                "Precision",
                                "Recall",
                                "F1",
                                "Accuracy",
                            ]
                            st.dataframe(
                                available_metrics.style.format(
                                    {
                                        "Precision": "{:.2%}",
                                        "Recall": "{:.2%}",
                                        "F1": "{:.2%}",
                                        "Accuracy": "{:.2%}",
                                    }
                                ),
                                width="stretch",
                                hide_index=True,
                            )
                        else:
                            st.warning(
                                "Precision、Recall、F1 暂未开放：需要在人工复核页中，"
                                f"分别完成至少 {label_status['minimum_per_stratum']} 条模型 A "
                                "预测正常样本和预测异常样本的独立复核。"
                            )
                        st.caption(
                            "这里不会把模型自己的预测当成真实标签。达到最低复核量后，"
                            "三模型将自动在同一批独立人工标签上计算加权指标。"
                        )

                    st.warning(benchmark["scientific_boundary"])
        except Exception as error:
            st.error(f"模型监控数据加载失败：{error}")

with evidence_tab:
    st.warning(
        "本页输出的是文献约束的代理标签，不是真实故障标签。自动审查可替代逐条初筛，"
        "但不能替代独立告警、工单或盲审真值。"
    )
    if st.button(
        "重新运行全量证据审查",
        width="stretch",
        key="run_model_a_evidence_review",
    ):
        try:
            with st.spinner("正在建立训练期局部基线并审查三模型并集候选..."):
                run_model_a_evidence_review()
                st.cache_data.clear()
            st.success("自动证据审查已更新。")
            st.rerun()
        except Exception as error:
            st.error(f"自动证据审查失败：{error}")

    evidence_files = [
        EVIDENCE_SUMMARY_PATH,
        EVIDENCE_CLASS_PROFILES_PATH,
        EVIDENCE_EVENTS_PATH,
        EVIDENCE_ROWS_PATH,
        EVIDENCE_REPORT_PATH,
    ]
    if not all(path.exists() for path in evidence_files):
        st.info("自动证据审查报告尚未生成。")
    else:
        try:
            evidence, class_profiles, evidence_events = load_model_a_evidence_data()
            unresolved = next(
                item
                for item in evidence["class_distribution"]
                if item["proxy_fault_class"] == "multivariate_unresolved_candidate"
            )
            evidence_metrics = st.columns(4)
            evidence_metrics[0].metric(
                "三模型并集候选", f"{evidence['candidate_rows']:,}"
            )
            evidence_metrics[1].metric(
                "连续事件", f"{evidence['candidate_events']:,}"
            )
            evidence_metrics[2].metric(
                "三模型共同候选", f"{evidence['model_vote_counts'].get('3', 0):,}"
            )
            evidence_metrics[3].metric(
                "保留未决", f"{unresolved['row_share']:.1%}"
            )

            distribution_tab, profile_tab, event_tab, method_tab = st.tabs(
                ["分类分布", "KPI 数值画像", "候选事件", "方法与边界"]
            )
            with distribution_tab:
                distribution = pd.DataFrame(evidence["class_distribution"])
                distribution = distribution.loc[distribution["rows"].gt(0)].copy()
                distribution = distribution.sort_values("rows", ascending=True)
                distribution_figure = px.bar(
                    distribution,
                    x="rows",
                    y="proxy_fault_class_zh",
                    orientation="h",
                    color="row_share",
                    labels={
                        "rows": "候选记录数",
                        "proxy_fault_class_zh": "代理分类",
                        "row_share": "候选占比",
                    },
                    color_continuous_scale="Viridis",
                )
                distribution_figure.update_layout(
                    height=520, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    distribution_figure,
                    width="stretch",
                    key="model_a_evidence_distribution",
                )
                distribution_table = distribution[
                    ["proxy_fault_class_zh", "rows", "events", "row_share"]
                ].copy()
                distribution_table.columns = [
                    "代理分类",
                    "记录数",
                    "事件数",
                    "候选占比",
                ]
                st.dataframe(
                    distribution_table.style.format({"候选占比": "{:.2%}"}),
                    width="stretch",
                    hide_index=True,
                )

            with profile_tab:
                visible_profiles = class_profiles.loc[class_profiles["rows"].gt(0)].copy()
                profile_view = visible_profiles[
                    [
                        "proxy_fault_class_zh",
                        "rows",
                        "events",
                        "rb_utilization_median",
                        "rrc_users_median",
                        "total_traffic_mb_median",
                        "traffic_per_active_user_proxy_median",
                        "cqi_composite_median",
                        "mimo_rank_effective_median",
                        "radio_unit_energy_consumption_median",
                        "median_event_minutes",
                        "q95_event_minutes",
                    ]
                ].copy()
                profile_view.columns = [
                    "代理分类",
                    "记录数",
                    "事件数",
                    "RB 利用率中位数 %",
                    "RRC 用户中位数",
                    "流量中位数 MB/15min",
                    "每活动用户流量代理中位数",
                    "CQI 中位数",
                    "MIMO Rank 中位数",
                    "RU 能耗中位数 Wh/15min",
                    "事件时长中位数 min",
                    "事件时长 Q95 min",
                ]
                st.dataframe(
                    profile_view.style.format(precision=2, na_rep="NA"),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "每活动用户流量是服务产出代理，不是真实 UE 吞吐率；CQI 仅做同小区相对比较。"
                )

            with event_tab:
                event_classes = {
                    item["proxy_fault_class_zh"]: item["proxy_fault_class"]
                    for item in evidence["class_distribution"]
                    if item["events"]
                }
                selected_event_class = st.selectbox(
                    "代理分类",
                    ["全部", *event_classes],
                    key="evidence_event_class",
                )
                selected_confidence = st.segmented_control(
                    "归类置信度",
                    ["全部", "高", "中", "低"],
                    default="全部",
                    key="evidence_event_confidence",
                )
                event_view = evidence_events.copy()
                if selected_event_class != "全部":
                    event_view = event_view.loc[
                        event_view["proxy_fault_class"].eq(
                            event_classes[selected_event_class]
                        )
                    ]
                confidence_map = {"高": "high", "中": "medium", "低": "low"}
                if selected_confidence != "全部":
                    event_view = event_view.loc[
                        event_view["proxy_confidence"].eq(
                            confidence_map[selected_confidence]
                        )
                    ]
                event_view = event_view.sort_values(
                    ["max_model_votes", "duration_minutes", "max_evidence_dimensions"],
                    ascending=False,
                ).head(500)
                st.dataframe(
                    event_view[
                        [
                            "event_id",
                            "base_station",
                            "sector",
                            "event_start",
                            "event_end",
                            "duration_minutes",
                            "proxy_fault_class_zh",
                            "proxy_confidence",
                            "max_model_votes",
                            "max_evidence_dimensions",
                            "mean_rb_utilization",
                            "mean_rrc_users",
                            "mean_total_traffic_mb",
                            "mean_cqi_composite",
                            "mean_mimo_rank_effective",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

            with method_tab:
                st.markdown(EVIDENCE_REPORT_PATH.read_text(encoding="utf-8"))
                st.caption(evidence["scientific_boundary"])

            download_columns = st.columns(4)
            download_columns[0].download_button(
                "下载逐行代理标签",
                EVIDENCE_ROWS_PATH.read_bytes(),
                file_name=EVIDENCE_ROWS_PATH.name,
                mime="application/gzip",
            )
            download_columns[1].download_button(
                "下载候选事件",
                EVIDENCE_EVENTS_PATH.read_bytes(),
                file_name=EVIDENCE_EVENTS_PATH.name,
                mime="text/csv",
            )
            download_columns[2].download_button(
                "下载数值画像",
                EVIDENCE_CLASS_PROFILES_PATH.read_bytes(),
                file_name=EVIDENCE_CLASS_PROFILES_PATH.name,
                mime="text/csv",
            )
            download_columns[3].download_button(
                "下载方法报告",
                EVIDENCE_REPORT_PATH.read_bytes(),
                file_name=EVIDENCE_REPORT_PATH.name,
                mime="text/markdown",
            )
        except Exception as error:
            st.error(f"自动证据审查数据加载失败：{error}")

with human_review_tab:
    if not EVALUATION_QUEUE_PATH.exists():
        st.warning("模型 A 分层随机评估样本尚未生成。")
        if st.button("生成分层随机评估样本", width="stretch"):
            try:
                with st.spinner("正在流式抽样并回填原始 KPI..."):
                    build_evaluation_queue()
                    st.cache_data.clear()
                st.success("评估样本已生成。")
                st.rerun()
            except Exception as error:
                st.error(f"评估样本生成失败：{error}")

    try:
        priority_queue, evaluation_queue = load_model_a_review_data()
        saved_reviews = list_model_a_reviews()
        review_lookup = {row["candidate_id"]: row for row in saved_reviews}
        review_metrics = compute_review_metrics(saved_reviews)
        confirmed_label_count = sum(
            row.get("ground_truth_label") in (0, 1) for row in saved_reviews
        )

        summary_columns = st.columns(4)
        summary_columns[0].metric("优先候选", len(priority_queue))
        summary_columns[1].metric("评估样本", len(evaluation_queue))
        summary_columns[2].metric("已保存复核", len(saved_reviews))
        summary_columns[3].metric("已形成真实标签", confirmed_label_count)

        workspace_tab, evaluation_tab, label_history_tab = st.tabs(
            ["复核工作台", "有标签评估", "标签记录"]
        )

        with workspace_tab:
            flash_message = st.session_state.pop("model_a_review_flash", None)
            if flash_message:
                st.success(flash_message)

            queue_type = st.segmented_control(
                "复核队列",
                ["priority_candidate", "evaluation_sample"],
                default="priority_candidate",
                format_func=lambda value: QUEUE_LABELS[value],
                key="model_a_review_queue_type",
            )
            queue = (
                priority_queue.copy()
                if queue_type == "priority_candidate"
                else evaluation_queue.copy()
            )
            if queue.empty:
                st.info("当前队列为空。")
            else:
                queue["复核状态"] = queue["candidate_id"].map(
                    lambda candidate_id: (
                        DECISION_LABELS[review_lookup[candidate_id]["review_decision"]]
                        if candidate_id in review_lookup
                        else "待复核"
                    )
                )
                filter_left, filter_right = st.columns(2)
                with filter_left:
                    status_filter = st.selectbox(
                        "复核状态",
                        ["all", "pending", "reviewed"],
                        format_func=lambda value: {
                            "all": "全部",
                            "pending": "待复核",
                            "reviewed": "已复核",
                        }[value],
                        key="model_a_review_status_filter",
                    )
                with filter_right:
                    if queue_type == "priority_candidate":
                        candidate_types = sorted(queue["candidate_type"].dropna().unique())
                        type_filter = st.selectbox(
                            "候选类型",
                            ["all", *candidate_types],
                            format_func=lambda value: (
                                "全部"
                                if value == "all"
                                else str(
                                    queue.loc[
                                        queue["candidate_type"].eq(value),
                                        "candidate_label",
                                    ].iloc[0]
                                )
                            ),
                            key="model_a_review_type_filter",
                        )
                    else:
                        type_filter = "all"

                filtered = queue
                if status_filter == "pending":
                    filtered = filtered.loc[~filtered["candidate_id"].isin(review_lookup)]
                elif status_filter == "reviewed":
                    filtered = filtered.loc[filtered["candidate_id"].isin(review_lookup)]
                if type_filter != "all":
                    filtered = filtered.loc[filtered["candidate_type"].eq(type_filter)]
                filtered = filtered.reset_index(drop=True)

                if filtered.empty:
                    st.info("当前筛选条件下没有记录。")
                else:
                    if queue_type == "priority_candidate":
                        table_columns = [
                            "candidate_id",
                            "review_priority_score",
                            "base_station",
                            "sector",
                            "timestamp",
                            "candidate_label",
                            "model_score",
                            "复核状态",
                        ]
                        table_labels = {
                            "candidate_id": "记录编号",
                            "review_priority_score": "优先级",
                            "base_station": "基站",
                            "sector": "扇区",
                            "timestamp": "时间",
                            "candidate_label": "候选类型",
                            "model_score": "异常分数",
                        }
                    else:
                        table_columns = [
                            "candidate_id",
                            "base_station",
                            "sector",
                            "timestamp",
                            "复核状态",
                        ]
                        table_labels = {
                            "candidate_id": "记录编号",
                            "base_station": "基站",
                            "sector": "扇区",
                            "timestamp": "时间",
                        }
                    table = filtered[table_columns].rename(columns=table_labels)
                    table_event = st.dataframe(
                        table,
                        width="stretch",
                        hide_index=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"model_a_review_table_{queue_type}",
                    )
                    selected_rows = table_event.selection.rows
                    if selected_rows:
                        candidate = filtered.iloc[selected_rows[0]]
                        candidate_id = str(candidate["candidate_id"])
                        existing_review = review_lookup.get(candidate_id)
                        blind_review = (
                            queue_type == "evaluation_sample"
                            and existing_review is None
                        )

                        st.divider()
                        st.subheader(f"复核记录 {candidate_id}")
                        details = st.columns(4)
                        details[0].metric("基站", str(candidate["base_station"]))
                        details[1].metric("扇区", str(candidate["sector"]))
                        candidate_time = pd.Timestamp(candidate["timestamp"])
                        details[2].metric(
                            "采集时间",
                            candidate_time.strftime("%Y-%m-%d"),
                            candidate_time.strftime("%H:%M"),
                            delta_color="off",
                        )
                        if blind_review:
                            details[3].metric("评估状态", "盲审")
                        else:
                            details[3].metric(
                                "模型判断",
                                "异常"
                                if int(candidate["model_prediction"]) == 1
                                else "正常",
                                f"分数 {float(candidate['model_score']):.4f}",
                                delta_color="off",
                            )

                        if not blind_review:
                            st.write(
                                f"候选解释：{candidate.get('explanation', '')}"
                            )
                        kpi_rows = [
                            {
                                "KPI": label,
                                "数值": candidate[feature],
                            }
                            for feature, label in FEATURE_LABELS.items()
                            if feature in candidate.index
                            and not pd.isna(candidate[feature])
                        ]
                        if kpi_rows:
                            with st.expander("KPI 明细"):
                                st.dataframe(
                                    pd.DataFrame(kpi_rows),
                                    width="stretch",
                                    hide_index=True,
                                )

                        existing_decision = (
                            existing_review["review_decision"]
                            if existing_review
                            else ""
                        )
                        existing_fault_type = (
                            existing_review.get("confirmed_fault_type") or ""
                            if existing_review
                            else ""
                        )
                        existing_source = (
                            existing_review["label_source"]
                            if existing_review
                            else ""
                        )
                        with st.form(f"model_a_review_form_{candidate_id}"):
                            form_left, form_right = st.columns(2)
                            with form_left:
                                decision = st.selectbox(
                                    "复核结论",
                                    ["", *DECISION_LABELS],
                                    index=["", *DECISION_LABELS].index(
                                        existing_decision
                                    ),
                                    format_func=lambda value: (
                                        "请选择"
                                        if not value
                                        else DECISION_LABELS[value]
                                    ),
                                )
                                fault_type = st.selectbox(
                                    "确认故障类型",
                                    ["", *FAULT_TYPE_LABELS],
                                    index=["", *FAULT_TYPE_LABELS].index(
                                        existing_fault_type
                                    ),
                                    format_func=lambda value: (
                                        "不适用或请选择"
                                        if not value
                                        else FAULT_TYPE_LABELS[value]
                                    ),
                                )
                                label_source = st.selectbox(
                                    "证据来源",
                                    ["", *LABEL_SOURCE_LABELS],
                                    index=["", *LABEL_SOURCE_LABELS].index(
                                        existing_source
                                    ),
                                    format_func=lambda value: (
                                        "请选择"
                                        if not value
                                        else LABEL_SOURCE_LABELS[value]
                                    ),
                                )
                            with form_right:
                                reviewer = st.text_input(
                                    "复核人",
                                    value=(
                                        existing_review.get("reviewer", "")
                                        if existing_review
                                        else ""
                                    ),
                                )
                                alarm_id = st.text_input(
                                    "告警编号",
                                    value=(
                                        existing_review.get("alarm_id") or ""
                                        if existing_review
                                        else ""
                                    ),
                                )
                                evidence_reference = st.text_input(
                                    "证据引用",
                                    value=(
                                        existing_review.get("evidence_reference") or ""
                                        if existing_review
                                        else ""
                                    ),
                                )
                            review_notes = st.text_area(
                                "复核说明",
                                value=(
                                    existing_review.get("review_notes") or ""
                                    if existing_review
                                    else ""
                                ),
                            )
                            submitted = st.form_submit_button(
                                "保存复核结果", type="primary", width="stretch"
                            )

                        if submitted:
                            if not decision:
                                st.error("请选择复核结论。")
                            elif decision == "confirmed_fault" and not fault_type:
                                st.error("确认故障时必须选择故障类型。")
                            elif not label_source:
                                st.error("请选择可追溯的证据来源。")
                            elif not reviewer.strip():
                                st.error("请填写复核人。")
                            else:
                                try:
                                    review = review_from_candidate(
                                        candidate,
                                        review_decision=decision,
                                        confirmed_fault_type=fault_type or None,
                                        label_source=label_source,
                                        alarm_id=alarm_id,
                                        evidence_reference=evidence_reference,
                                        review_notes=review_notes,
                                        reviewer=reviewer,
                                        reviewed_at=datetime.now().astimezone(),
                                    )
                                    save_model_a_review(review)
                                    export_model_a_reviews()
                                    st.session_state["model_a_review_flash"] = (
                                        f"{candidate_id} 的复核结果已保存。"
                                    )
                                    st.rerun()
                                except Exception as error:
                                    st.error(f"复核结果保存失败：{error}")

        with evaluation_tab:
            evaluation_target = len(evaluation_queue)
            progress = (
                min(review_metrics["reviewed_total"] / evaluation_target, 1.0)
                if evaluation_target
                else 0.0
            )
            progress_columns = st.columns(4)
            progress_columns[0].metric("评估样本总数", evaluation_target)
            progress_columns[1].metric(
                "已完成复核", review_metrics["reviewed_total"]
            )
            progress_columns[2].metric(
                "有效真实标签", review_metrics["confirmed_total"]
            )
            progress_columns[3].metric(
                "暂不确定", review_metrics["uncertain_total"]
            )
            st.progress(progress)

            reviewed_normal = review_metrics["reviewed_by_prediction"][0]
            reviewed_anomaly = review_metrics["reviewed_by_prediction"][1]
            if review_metrics["metrics_available"]:
                metric_columns = st.columns(4)
                metric_columns[0].metric(
                    "Precision", f"{review_metrics['precision']:.3f}"
                )
                metric_columns[1].metric(
                    "Recall", f"{review_metrics['recall']:.3f}"
                )
                metric_columns[2].metric("F1", f"{review_metrics['f1']:.3f}")
                metric_columns[3].metric(
                    "Accuracy", f"{review_metrics['accuracy']:.3f}"
                )
            else:
                st.info(
                    "完整指标暂未解锁：模型正常与模型异常分层分别至少需要 "
                    f"{MIN_REVIEWS_PER_STRATUM} 条有效真实标签。"
                    f"当前分别为 {reviewed_normal} 和 {reviewed_anomaly} 条。"
                )

            if review_metrics["confirmed_total"]:
                raw = review_metrics["raw_confusion"]
                weighted = review_metrics["weighted_confusion"]
                confusion_left, confusion_right = st.columns(2)
                with confusion_left:
                    st.subheader("已复核样本混淆矩阵")
                    st.dataframe(
                        pd.DataFrame(
                            [[raw["tn"], raw["fp"]], [raw["fn"], raw["tp"]]],
                            index=["真实正常", "真实故障"],
                            columns=["模型正常", "模型异常"],
                        ),
                        width="stretch",
                    )
                with confusion_right:
                    st.subheader("分层加权估计")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                [weighted["tn"], weighted["fp"]],
                                [weighted["fn"], weighted["tp"]],
                            ],
                            index=["真实正常", "真实故障"],
                            columns=["模型正常", "模型异常"],
                        ),
                        width="stretch",
                    )
            st.caption(review_metrics["scientific_note"])

        with label_history_tab:
            if not LABEL_EXPORT_PATH.exists():
                export_model_a_reviews()
            if not saved_reviews:
                st.info("尚未保存人工复核标签。")
            else:
                labels = pd.DataFrame(saved_reviews).drop(
                    columns=["source_snapshot"], errors="ignore"
                )
                labels["复核结论"] = labels["review_decision"].map(
                    DECISION_LABELS
                )
                labels["故障类型"] = labels["confirmed_fault_type"].map(
                    FAULT_TYPE_LABELS
                )
                labels["证据来源"] = labels["label_source"].map(
                    LABEL_SOURCE_LABELS
                )
                labels["队列"] = labels["queue_type"].map(QUEUE_LABELS)
                st.dataframe(
                    labels[
                        [
                            "candidate_id",
                            "base_station",
                            "sector",
                            "candidate_timestamp",
                            "队列",
                            "复核结论",
                            "故障类型",
                            "证据来源",
                            "alarm_id",
                            "reviewer",
                            "reviewed_at",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            st.download_button(
                "导出独立标签 CSV",
                LABEL_EXPORT_PATH.read_bytes(),
                file_name="model_a_confirmed_labels.csv",
                mime="text/csv",
                width="stretch",
            )
    except Exception as error:
        st.error(f"人工复核工作台加载失败：{error}")

with b1_tab:
    b1_artifacts = [
        B1_SUMMARY_PATH,
        B1_SCENARIO_METRICS_PATH,
        B1_CONFUSION_PATH,
        B1_FEATURE_IMPORTANCE_PATH,
        B1_SOURCE_METRICS_PATH,
        B1_SOURCE_CONFUSION_PATH,
        B1_ALGORITHM_BENCHMARK_PATH,
        B1_RUN_METRICS_PATH,
        B1_EVENT_METRICS_PATH,
        B1_ARTIFACT_MANIFEST_PATH,
    ]
    if not all(path.exists() for path in b1_artifacts):
        st.info("模型 B1 完整数据评估尚未生成。")
    else:
        try:
            (
                b1_summary,
                scenario_metrics,
                b1_confusion,
                feature_importance,
                source_metrics,
                source_confusion,
                algorithm_benchmark,
                run_metrics,
                event_metrics,
                artifact_manifest,
            ) = load_model_b1_evaluation_data()
            overall = scenario_metrics.loc[
                scenario_metrics["scenario"].eq("overall")
            ].iloc[0]
            metrics = st.columns(4)
            metrics[0].metric("Precision", f"{overall['precision']:.3f}")
            metrics[1].metric("Recall", f"{overall['recall']:.3f}")
            metrics[2].metric("F1", f"{overall['f1']:.3f}")
            metrics[3].metric("ROC-AUC", f"{overall['roc_auc']:.3f}")
            st.caption(b1_summary["scientific_note"])

            (
                scenario_tab,
                confusion_tab,
                importance_tab,
                source_tab,
                operation_tab,
                integrity_tab,
                quality_tab,
            ) = st.tabs(
                [
                    "分场景指标",
                    "混淆矩阵",
                    "特征解释",
                    "来源分类",
                    "算法与事件",
                    "评估完整性",
                    "数据质检",
                ]
            )
            scenario_labels = {
                "overall": "总体",
                "platform": "平台",
                "radio": "无线",
                "network": "网络",
                "mixed": "混合",
            }
            with scenario_tab:
                metric_view = scenario_metrics.copy()
                metric_view["场景"] = metric_view["scenario"].map(scenario_labels)
                chart_data = metric_view.melt(
                    id_vars="场景",
                    value_vars=["precision", "recall", "f1", "roc_auc"],
                    var_name="指标",
                    value_name="得分",
                )
                metric_figure = px.bar(
                    chart_data,
                    x="场景",
                    y="得分",
                    color="指标",
                    barmode="group",
                    color_discrete_sequence=[
                        "#466A8F",
                        "#24735C",
                        "#C58B1D",
                        "#C94F3D",
                    ],
                )
                metric_figure.update_layout(
                    height=390, margin=dict(l=10, r=10, t=20, b=10)
                )
                metric_figure.update_yaxes(range=[0, 1])
                st.plotly_chart(
                    metric_figure,
                    width="stretch",
                    key="model_b1_scenario_metrics",
                )
                st.dataframe(
                    metric_view[
                        [
                            "场景",
                            "rows",
                            "positive_rows",
                            "negative_rows",
                            "precision",
                            "recall",
                            "f1",
                            "roc_auc",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

            with confusion_tab:
                selected_scenario = st.segmented_control(
                    "评估场景",
                    list(scenario_labels.values()),
                    default="总体",
                    key="b1_confusion_scenario",
                )
                scenario_key = next(
                    key
                    for key, value in scenario_labels.items()
                    if value == selected_scenario
                )
                matrix_data = b1_confusion.loc[
                    b1_confusion["scenario"].eq(scenario_key)
                ].pivot(index="actual", columns="predicted", values="count")
                matrix_data = matrix_data.reindex(
                    index=["normal", "anomaly"],
                    columns=["normal", "anomaly"],
                    fill_value=0,
                )
                matrix_figure = px.imshow(
                    matrix_data,
                    text_auto=True,
                    labels={"x": "预测", "y": "真实", "color": "数量"},
                    color_continuous_scale="Blues",
                )
                matrix_figure.update_layout(
                    height=430, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    matrix_figure,
                    width="stretch",
                    key="model_b1_confusion_matrix",
                )

            with importance_tab:
                selected_model = st.segmented_control(
                    "解释对象",
                    ["异常检测", "来源分类"],
                    default="异常检测",
                    key="b1_importance_model",
                )
                model_key = (
                    "anomaly_detector"
                    if selected_model == "异常检测"
                    else "source_classifier"
                )
                top_features = feature_importance.loc[
                    feature_importance["model"].eq(model_key)
                ].nsmallest(20, "rank")
                feature_figure = px.bar(
                    top_features.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    color="modality",
                    labels={"importance": "重要性", "feature": "特征", "modality": "模态"},
                    color_discrete_map={"platform": "#466A8F", "radio": "#C58B1D"},
                )
                feature_figure.update_layout(
                    height=620, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    feature_figure,
                    width="stretch",
                    key="model_b1_feature_importance",
                )

            with source_tab:
                source_view = source_metrics.copy()
                source_view["来源"] = source_view["source"].map(scenario_labels)
                source_view["评估状态"] = source_view["evaluation_status"].map(
                    {
                        "independent_held_out_run": "独立运行留出",
                        "not_estimable_single_official_run": "仅一个官方运行，无法独立估计",
                        "not_present_in_held_out_source_test": "来源测试集无样本",
                    }
                )
                st.dataframe(
                    source_view[
                        [
                            "来源",
                            "评估状态",
                            "support",
                            "precision",
                            "recall",
                            "f1",
                            "roc_auc_ovr",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
                source_matrix = source_confusion.pivot(
                    index="actual", columns="predicted", values="count"
                ).reindex(index=["platform", "radio", "network", "mixed"], columns=["platform", "radio", "network", "mixed"], fill_value=0)
                source_figure = px.imshow(
                    source_matrix,
                    text_auto=True,
                    labels={"x": "预测来源", "y": "真实来源", "color": "数量"},
                    color_continuous_scale="YlOrRd",
                )
                source_figure.update_layout(
                    height=470, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    source_figure,
                    width="stretch",
                    key="model_b1_source_confusion",
                )

            with operation_tab:
                st.write("算法仅使用按实验运行分组的训练集 OOF 结果进行选择。")
                development_candidate = b1_summary.get(
                    "development_selected_candidate", "未知"
                )
                deployed_candidate = b1_summary.get("selected_candidate", "未知")
                if b1_summary.get("promotion_decision") == "retain_incumbent":
                    st.info(
                        f"开发阶段选中 {development_candidate}，但其冻结测试集 F1 未超过"
                        f"现有模型，因此正式部署继续使用 {deployed_candidate}。"
                    )
                st.dataframe(
                    algorithm_benchmark[
                        [
                            "candidate",
                            "algorithm_label",
                            "feature_set",
                            "threshold",
                            "selection_objective",
                            "weighted_f1",
                            "row_f1",
                            "row_roc_auc",
                            "oof_training_seconds",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
                event_columns = st.columns(4)
                event_columns[0].metric(
                    "事件 F1", f"{event_metrics['event_f1']:.3f}"
                )
                event_columns[1].metric(
                    "事件召回率", f"{event_metrics['event_recall']:.1%}"
                )
                event_columns[2].metric(
                    "误报事件", event_metrics["false_alarm_events"]
                )
                event_columns[3].metric(
                    "每小时误报",
                    f"{event_metrics.get('false_alarms_per_hour', 0):.1f}",
                )
                confidence_interval = b1_summary.get("f1_run_bootstrap_95pct", {})
                if confidence_interval:
                    st.caption(
                        "按实验运行 Bootstrap 的 F1 95% 区间："
                        f"{confidence_interval['f1_95pct_lower']:.3f} - "
                        f"{confidence_interval['f1_95pct_upper']:.3f}。"
                    )
                st.dataframe(
                    run_metrics.sort_values(["scenario", "f1"]),
                    width="stretch",
                    hide_index=True,
                )

            with integrity_tab:
                for role, artifact in artifact_manifest.items():
                    st.write(f"{role}：{artifact.get('purpose', '')}")
                    if artifact.get("path"):
                        st.code(artifact["path"], language=None)
                    if artifact.get("sha256"):
                        st.caption(f"SHA-256：{artifact['sha256']}")
                st.success("冻结测试预测由评估模型生成，部署模型不参与指标计算。")

            with quality_tab:
                quality = b1_summary["data_quality_report"]
                quality_metrics = st.columns(4)
                quality_metrics[0].metric("实验运行", quality["runs"])
                quality_metrics[1].metric("数据行", quality["rows"])
                quality_metrics[2].metric("平台特征", quality["platform_feature_count"])
                quality_metrics[3].metric("无线特征", quality["radio_feature_count"])
                st.write(
                    f"训练运行 {quality['binary_train_runs']} 个，测试运行 "
                    f"{quality['binary_test_runs']} 个，重叠运行 "
                    f"{len(quality['binary_run_overlap'])} 个。"
                )
                st.caption(quality["source_evaluation_boundary"])
        except Exception as error:
            st.error(f"模型 B1 评估数据加载失败：{error}")

with b2_tab:
    b2_artifacts = [
        B2_SUMMARY_PATH,
        B2_LABEL_AUDIT_PATH,
        B2_THRESHOLD_SENSITIVITY_PATH,
    ]
    if not all(path.exists() for path in b2_artifacts):
        st.info("模型 B2 验证报告尚未生成。")
    else:
        try:
            b2_summary, b2_audit, b2_sensitivity = load_model_b2_evaluation_data()
            b2_metrics = st.columns(4)
            b2_metrics[0].metric("推理窗口", b2_summary["rows"])
            b2_metrics[1].metric(
                "官方阈值候选", b2_summary["ml_anomaly_count"]
            )
            b2_metrics[2].metric(
                "持续告警窗口", b2_summary.get("operational_anomaly_count", 0)
            )
            b2_metrics[3].metric(
                "持续事件", b2_summary.get("operational_events", {}).get("event_count", 0)
            )
            st.warning("官方发布数据没有逐窗口真实标签，因此不计算 F1 或 ROC-AUC。")
            b2_threshold_tab, b2_label_tab, b2_quality_tab = st.tabs(
                ["阈值敏感性", "标签审计", "输入质量"]
            )
            with b2_threshold_tab:
                threshold_figure = px.line(
                    b2_sensitivity,
                    x="threshold",
                    y=["raw_anomaly_rate", "operational_anomaly_rate"],
                    markers=True,
                    labels={"value": "异常窗口比例", "variable": "输出类型"},
                    color_discrete_sequence=["#C94F3D", "#24735C"],
                )
                threshold_figure.update_layout(
                    height=390, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(
                    threshold_figure,
                    width="stretch",
                    key="model_b2_threshold_sensitivity",
                )
                st.caption("持续告警为 5 个窗口中至少 3 个命中，只用于事件汇总，未使用标签调优。")
            with b2_label_tab:
                st.write(b2_audit["conclusion"])
                st.write(f"已审计文件：{b2_audit['inspected_file_count']} 个")
                st.code(b2_audit["source_file"], language=None)
                st.caption(b2_audit["label_policy"])
            with b2_quality_tab:
                quality = b2_summary.get("input_quality", {})
                quality_columns = st.columns(3)
                quality_columns[0].metric(
                    "最大 |Robust Z|", f"{quality.get('maximum_abs_robust_z', 0):.2f}"
                )
                quality_columns[1].metric(
                    "极端特征比例",
                    f"{quality.get('mean_extreme_feature_fraction', 0):.2%}",
                )
                quality_columns[2].metric(
                    "阈值附近窗口",
                    f"{b2_summary.get('near_threshold_fraction', 0):.1%}",
                )
                if (
                    quality.get("maximum_abs_robust_z", 0) > 100
                    or quality.get("mean_extreme_feature_fraction", 0) > 0.1
                ):
                    st.warning(
                        "当前样本与官方 RobustScaler 的训练分布存在明显偏移，"
                        "LSTM 输出只能视为待验证的干扰候选。"
                    )
                st.caption(b2_summary["scientific_note"])
        except Exception as error:
            st.error(f"模型 B2 验证数据加载失败：{error}")

with vision_tab:
    if VISION_VALIDATION_REPORT_PATH.exists():
        with st.expander("公开数据、外部验证与现场边界", expanded=False):
            readiness, furg_validation = load_vision_validation_data()
            readiness_cards = st.columns(3)
            readiness_cards[0].metric("登记来源", readiness["source_count"])
            readiness_cards[1].metric("本地可用", readiness["ready_count"])
            readiness_cards[2].metric(
                "受阻或隔离", readiness["blocked_or_quarantined_count"]
            )
            source_view = pd.DataFrame(readiness["sources"])[
                ["title", "role", "license_status", "readiness", "scientific_limit"]
            ].copy()
            source_view.columns = ["数据源", "用途", "许可状态", "准备状态", "科学边界"]
            st.dataframe(source_view, width="stretch", hide_index=True)
            if furg_validation:
                furg_cards = st.columns(4)
                furg_cards[0].metric(
                    "FURG 帧级 F1", f"{furg_validation['frame_level']['f1']:.3f}"
                )
                furg_cards[1].metric(
                    "FURG 火焰框 AP50",
                    f"{furg_validation['object_level_fire_only']['ap50_101_point']:.3f}",
                )
                furg_cards[2].metric(
                    "FURG 视频级 F1", f"{furg_validation['video_level']['f1']:.3f}"
                )
                furg_cards[3].metric(
                    "负视频误报/分钟",
                    f"{furg_validation['negative_video_false_alarm_frames_per_minute_mean']:.2f}",
                )
                st.caption(furg_validation["scientific_boundary"])
            st.warning(
                "公开或仿真数据只能支撑工程原型。没有目标机房、摄像头独立的现场数据时，"
                "页面不会将视觉结果标记为现场性能。"
            )
    vision_input, vision_settings = st.columns(2)
    with vision_input:
        use_vision_sample = st.toggle(
            "使用 YOLO 官方真实示例图", value=True, key="vision_sample"
        )
        vision_upload = st.file_uploader(
            "当前巡检图片",
            type=["jpg", "jpeg", "png"],
            disabled=use_vision_sample,
            key="vision_only_upload",
        )
    with vision_settings:
        enable_yolo = st.toggle(
            "启用 YOLO 目标检测", value=True, key="vision_enable_yolo"
        )
        enable_reference = st.toggle(
            "启用固定机位参考帧对比", value=False, key="vision_enable_reference"
        )
        reference_upload = st.file_uploader(
            "正常状态参考图片",
            type=["jpg", "jpeg", "png"],
            disabled=not enable_reference,
            key="vision_reference_upload",
        )

    button_label = "运行 OpenCV + YOLO 巡检" if enable_yolo else "运行 OpenCV 巡检"
    if st.button(button_label, width="stretch"):
        try:
            if use_vision_sample:
                image = cv2.imread(str(SAMPLE_IMAGE))
            elif vision_upload:
                image = decode_image(vision_upload.getvalue())
            else:
                image = None
            if image is None:
                st.error("请选择可读取的巡检图片。")
            else:
                reference_image = (
                    decode_image(reference_upload.getvalue())
                    if enable_reference and reference_upload
                    else None
                )
                with st.spinner("正在执行 OpenCV 质检与视觉推理..."):
                    st.session_state["vision_analysis"] = (
                        get_vision_inspector().inspect(
                            image,
                            reference_image=reference_image,
                            run_yolo=enable_yolo,
                        )
                    )
        except Exception as error:
            st.error(f"视觉巡检失败：{error}")
    if "vision_analysis" in st.session_state:
        summary, annotated = st.session_state["vision_analysis"]
        quality = summary["quality"]
        cols = st.columns(4)
        cols[0].metric("OpenCV 质量分", f"{quality['quality_score']}/100")
        cols[1].metric(
            "质量状态", VISION_STATUS_LABELS.get(quality["quality_status"], "未知")
        )
        cols[2].metric("图像分辨率", f"{quality['width']} × {quality['height']}")
        cols[3].metric("OpenCV 耗时", f"{summary['processing_ms']} ms")

        quality_tab, detection_tab, comparison_tab = st.tabs(
            ["OpenCV 质检", "YOLO 目标", "参考帧对比"]
        )
        with quality_tab:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            if quality["quality_flags"]:
                flag_frame = pd.DataFrame(
                    [
                        {
                            "问题": VISION_FLAG_LABELS.get(flag, flag),
                            "代码": flag,
                            "等级": quality["flag_severity"].get(flag, "warning"),
                        }
                        for flag in quality["quality_flags"]
                    ]
                )
                st.dataframe(flag_frame, width="stretch", hide_index=True)
            else:
                st.success("未发现影响检测的图像质量问题。")

            dynamic_range = quality.get("dynamic_range", [None, None])
            if isinstance(dynamic_range, (list, tuple)) and len(dynamic_range) >= 2:
                dynamic_range_rows = [
                    {"指标": "动态范围下限", "数值": dynamic_range[0]},
                    {"指标": "动态范围上限", "数值": dynamic_range[1]},
                ]
            else:
                dynamic_range_rows = [{"指标": "动态范围", "数值": dynamic_range}]
            quality_metrics = pd.DataFrame(
                [
                    {"指标": "亮度均值", "数值": quality["brightness"]},
                    {"指标": "对比度", "数值": quality["contrast"]},
                    *dynamic_range_rows,
                    {"指标": "拉普拉斯清晰度", "数值": quality["blur_score"]},
                    {"指标": "边缘密度", "数值": quality["edge_density"]},
                    {"指标": "信息熵", "数值": quality["entropy"]},
                    {"指标": "噪声残差", "数值": quality["noise_score"]},
                    {"指标": "偏色分数", "数值": quality["color_cast_score"]},
                    {"指标": "暗像素比例", "数值": quality["dark_pixel_ratio"]},
                    {"指标": "亮像素比例", "数值": quality["bright_pixel_ratio"]},
                    {"指标": "平坦区域比例", "数值": quality["flat_region_ratio"]},
                ]
            )
            st.dataframe(quality_metrics, width="stretch", hide_index=True)
            if quality["local_exposure_regions"]:
                st.subheader("局部曝光异常区域")
                st.dataframe(
                    pd.DataFrame(quality["local_exposure_regions"]),
                    width="stretch",
                    hide_index=True,
                )

        with detection_tab:
            if summary["yolo_enabled"]:
                detection_metrics = st.columns(4)
                detection_metrics[0].metric("目标数量", summary["detection_count"])
                detection_metrics[1].metric(
                    "类别数量", len(summary["observed_classes"])
                )
                detection_metrics[2].metric("推理耗时", f"{summary['inference_ms']} ms")
                detection_metrics[3].metric("运行设备", summary["device"])
                if summary["detections"]:
                    st.dataframe(
                        pd.DataFrame(summary["detections"]),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("本次 YOLO 推理没有检出置信度达标的目标。")
                if summary["model_scope"] == "generic_coco":
                    st.caption(
                        "当前为 COCO 通用目标模型，只用于人员、车辆等通用类别；"
                        "不能把颜色区域或普通目标冒充成火焰、烟雾结论。"
                    )
                elif summary["model_scope"] == "specialized_fire_smoke":
                    st.warning(
                        "当前烟火模型来自公开数据训练，尚未完成机房现场外部验证。"
                    )
            else:
                st.info("本次仅运行 OpenCV 质检，没有加载 YOLO 模型。")

        with comparison_tab:
            comparison = summary.get("scene_comparison")
            if comparison is None:
                st.info("启用固定机位参考帧并上传正常状态图片后，可检测结构或光照变化。")
            else:
                comparison_metrics = st.columns(4)
                comparison_metrics[0].metric(
                    "对比状态",
                    SCENE_STATUS_LABELS.get(comparison["status"], comparison["status"]),
                )
                comparison_metrics[1].metric(
                    "变化像素", f"{comparison['changed_pixel_ratio']:.1%}"
                )
                comparison_metrics[2].metric(
                    "平均像素差", comparison["mean_absolute_difference"]
                )
                comparison_metrics[3].metric(
                    "亮度变化", comparison["brightness_delta"]
                )
                if comparison["changed_regions"]:
                    st.dataframe(
                        pd.DataFrame(comparison["changed_regions"]),
                        width="stretch",
                        hide_index=True,
                    )
                st.caption(
                    "参考帧对比适用于固定机位；检测结果是场景变化候选，需要结合视频和人工确认。"
                )

with integration_tab:
    virtual_5g_summary = None
    if VIRTUAL_5G_SUMMARY_PATH.exists():
        try:
            virtual_5g_summary = json.loads(
                VIRTUAL_5G_SUMMARY_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            virtual_5g_summary = None
    saved_virtual_snapshot = (
        virtual_5g_summary.get("latest", {}) if virtual_5g_summary else {}
    )
    kpi_configured = bool(
        os.getenv("AI5G_KPI_DROP_DIR") or os.getenv("AI5G_KPI_URL")
        or saved_virtual_snapshot
    )
    camera_readiness = virtual_camera_readiness()
    camera_runtime = camera_readiness["virtual_runtime"]
    camera_configured = bool(camera_readiness["configured"])
    camera_status_label = (
        "运行中"
        if camera_readiness.get("running") is True
        else "已配置"
        if camera_configured
        else "待配置"
    )
    api_key_configured = bool(os.getenv("AI5G_API_KEY"))
    readiness_columns = st.columns(5)
    readiness_columns[0].metric("KPI 接入", "已配置" if kpi_configured else "待配置")
    readiness_columns[1].metric(
        "摄像头接入", camera_status_label
    )
    readiness_columns[2].metric(
        "API 鉴权", "已启用" if api_key_configured else "仅限本机"
    )
    readiness_columns[3].metric(
        "虚拟 5G", "已采集" if saved_virtual_snapshot else "待采集"
    )
    readiness_columns[4].metric(
        "烟火专用模型", "已就绪" if FIRE_SMOKE_MODEL_PATH.exists() else "待训练"
    )

    connector_rows = [
        {
            "接入对象": "Open5GS + UERANSIM",
            "协议/方式": "Prometheus / Docker / TUN",
            "代码状态": "运行态 KPI 已支持",
            "现场状态": "已采集" if saved_virtual_snapshot else "待启动实验环境",
        },
        {
            "接入对象": "5G KPI 文件目录",
            "协议/方式": "CSV file drop",
            "代码状态": "已支持",
            "现场状态": "已配置" if os.getenv("AI5G_KPI_DROP_DIR") else "待设备路径",
        },
        {
            "接入对象": "5G KPI HTTP 接口",
            "协议/方式": "HTTPS CSV",
            "代码状态": "已支持",
            "现场状态": "已配置" if os.getenv("AI5G_KPI_URL") else "待接口地址",
        },
        {
            "接入对象": "O-RAN/厂商网管",
            "协议/方式": "O1 / NETCONF / RESTCONF / SNMP",
            "代码状态": "连接器边界已建立",
            "现场状态": "待设备型号与 YANG/字段字典",
        },
        {
            "接入对象": "FFmpeg + MediaMTX 虚拟摄像头",
            "协议/方式": "RTSP / HLS",
            "代码状态": "运行态检测、抓帧与 Agent 巡检已支持",
            "现场状态": (
                "运行中" if camera_readiness.get("running") else "待启动"
            ),
        },
        {
            "接入对象": "网络摄像头",
            "协议/方式": "RTSP / ONVIF Profile T",
            "代码状态": "抓帧已支持",
            "现场状态": (
                "已配置"
                if camera_readiness.get("source_kind") == "environment"
                else "待 RTSP 地址"
            ),
        },
    ]
    st.dataframe(pd.DataFrame(connector_rows), width="stretch", hide_index=True)

    st.subheader("虚拟 5G 实验环境")
    st.caption(
        "这里采集的是 Open5GS/UERANSIM 当前运行产生的真实观测值，不是随机生成数据；"
        "但它仍属于协议级虚拟实验环境，不代表商用现网 PM，也不包含真实射频/物理层 KPI。"
    )
    if st.button(
        "采集一次虚拟 5G KPI",
        key="collect_virtual_5g_kpi",
        width="stretch",
    ):
        try:
            with st.spinner("正在核验容器、注册、会话、TUN 计数和网络连通性..."):
                snapshot = collect_virtual_5g_kpi()
            st.session_state["virtual_5g_snapshot"] = snapshot.model_dump()
            if snapshot.quality_status == "error":
                st.error("采集完成，但实验环境未达到可用状态。")
            elif snapshot.quality_status == "warning":
                st.warning("采集完成，存在需要保留的数据质量告警。")
            else:
                st.success("虚拟 5G 运行态 KPI 采集完成。")
        except Exception as error:
            st.error(f"虚拟 5G KPI 采集失败：{error}")

    virtual_snapshot = st.session_state.get(
        "virtual_5g_snapshot", saved_virtual_snapshot
    )
    if virtual_snapshot:
        status_labels = {
            "healthy": "健康",
            "warning": "有警告",
            "error": "异常",
        }
        virtual_columns = st.columns(5)
        virtual_columns[0].metric(
            f"数据质量（{virtual_snapshot.get('quality_score', 0)}/100）",
            status_labels.get(
                virtual_snapshot.get("quality_status"),
                virtual_snapshot.get("quality_status", "未知"),
            ),
        )
        virtual_columns[1].metric(
            "运行容器",
            (
                f"{virtual_snapshot.get('running_container_count', 0)}/"
                f"{virtual_snapshot.get('expected_container_count', 17)}"
            ),
        )
        virtual_columns[2].metric(
            "gNB / UE",
            (
                f"{virtual_snapshot.get('gnb_count', 0)}/"
                f"{virtual_snapshot.get('ran_ue_count', 0)}"
            ),
        )
        virtual_columns[3].metric(
            "SMF / UPF 会话",
            (
                f"{virtual_snapshot.get('smf_session_count', 0)}/"
                f"{virtual_snapshot.get('upf_session_count', 0)}"
            ),
        )
        virtual_columns[4].metric(
            "网关丢包",
            (
                f"{virtual_snapshot.get('gateway_ping_loss_pct', 0):.1f}%"
                if virtual_snapshot.get("gateway_ping_loss_pct") is not None
                else "无数据"
            ),
        )

        runtime_rows = [
            {
                "运行态 KPI": "已注册用户",
                "当前值": str(
                    virtual_snapshot.get("registered_subscriber_count", "无数据")
                ),
                "证据来源": "AMF Prometheus",
            },
            {
                "运行态 KPI": "QoS Flow",
                "当前值": str(virtual_snapshot.get("qos_flow_count", "无数据")),
                "证据来源": "UPF Prometheus",
            },
            {
                "运行态 KPI": "PFCP 会话",
                "当前值": str(
                    virtual_snapshot.get("pfcp_session_count", "无数据")
                ),
                "证据来源": "SMF Prometheus",
            },
            {
                "运行态 KPI": "UE 地址",
                "当前值": virtual_snapshot.get("ue_ipv4"),
                "证据来源": "uesimtun0",
            },
            {
                "运行态 KPI": "UE TUN 收/发包",
                "当前值": (
                    f"{virtual_snapshot.get('ue_tunnel_rx_packets', 0)}/"
                    f"{virtual_snapshot.get('ue_tunnel_tx_packets', 0)}"
                ),
                "证据来源": "Linux sysfs",
            },
            {
                "运行态 KPI": "网关平均 RTT",
                "当前值": (
                    f"{virtual_snapshot.get('gateway_ping_average_ms', 0):.3f} ms"
                    if virtual_snapshot.get("gateway_ping_average_ms") is not None
                    else None
                ),
                "证据来源": "uesimtun0 ICMP",
            },
            {
                "运行态 KPI": "公网平均 RTT",
                "当前值": (
                    f"{virtual_snapshot.get('internet_ping_average_ms', 0):.3f} ms"
                    if virtual_snapshot.get("internet_ping_average_ms") is not None
                    else None
                ),
                "证据来源": "uesimtun0 ICMP",
            },
        ]
        st.dataframe(pd.DataFrame(runtime_rows), width="stretch", hide_index=True)

        virtual_warnings = virtual_snapshot.get("warnings", [])
        if virtual_warnings:
            with st.expander("数据质量告警", expanded=True):
                for warning in virtual_warnings:
                    st.write(f"- {warning}")
        st.caption(
            f"采集时间：{virtual_snapshot.get('timestamp', '未知')}；"
            f"历史 CSV：{VIRTUAL_5G_KPI_PATH}"
        )
        st.download_button(
            "导出本次运行态 KPI JSON",
            data=json.dumps(virtual_snapshot, ensure_ascii=False, indent=2),
            file_name="virtual_5g_kpi_snapshot.json",
            mime="application/json",
            key="download_virtual_5g_kpi",
        )
        st.info(
            "当前字段用于验证核心网、注册、会话和用户面链路。"
            "它与模型 A/B1/B2 的训练字段不同，因此不会被强行送入已有模型。"
        )
    else:
        st.info("启动 Open5GS 和虚拟 RAN/UE 后，点击上方按钮采集第一条运行态 KPI。")

    st.subheader("GNU Radio 故障注入评估")
    virtual_experiments = virtual_5g_experiment_status()
    active_experiment = virtual_experiments.get("active") or {}
    virtual_evaluation = virtual_experiments.get("evaluation") or {}
    alignment_quality = virtual_experiments.get("alignment_quality") or {}
    evaluation_metrics = virtual_evaluation.get("metrics", {})
    campaign_summary = virtual_evaluation.get("campaign_summary", {})
    evaluated_experiment_count = campaign_summary.get("experiment_count")
    if evaluated_experiment_count is None:
        evaluated_experiment_count = virtual_experiments.get("completed_count", 0)
    evaluation_columns = st.columns(5)
    evaluation_columns[0].metric(
        "当前活动实验",
        evaluated_experiment_count,
    )
    evaluation_columns[1].metric(
        "当前场景",
        active_experiment.get("label_zh", "未运行"),
    )
    evaluation_columns[2].metric(
        "可评估窗口",
        virtual_evaluation.get("eligible_samples", 0),
    )
    evaluation_columns[3].metric(
        "实验 F1",
        (
            f"{evaluation_metrics['f1']:.3f}"
            if evaluation_metrics.get("f1") is not None
            else "待生成"
        ),
    )
    evaluation_columns[4].metric(
        "内存停止线",
        f"{virtual_experiments.get('memory_stop_threshold_percent', 88):.0f}%",
    )
    historical_count = virtual_experiments.get("completed_count", 0)
    if historical_count != evaluated_experiment_count:
        st.caption(
            f"当前报告活动包含 {evaluated_experiment_count} 个实验；历史清单累计 {historical_count} 个完成记录。"
        )

    scenario_rows = []
    for scenario, spec in virtual_experiments.get("supported_scenarios", {}).items():
        scenario_rows.append(
            {
                "场景": spec.get("label_zh", scenario),
                "类型": "故障" if spec.get("is_fault") else "正常基线",
                "作用域": spec.get("domain"),
                "默认参数": json.dumps(
                    spec.get("defaults", {}), ensure_ascii=False, sort_keys=True
                ),
                "强度级别": " / ".join(spec.get("severity_profiles", {}).keys()),
            }
        )
    if scenario_rows:
        st.dataframe(pd.DataFrame(scenario_rows), width="stretch", hide_index=True)

    if alignment_quality:
        alignment_status = alignment_quality.get("quality_status", "unknown")
        alignment_message = (
            f"时间对齐质检：{alignment_status}；"
            f"有效 {alignment_quality.get('eligible_rows', 0)} 行，"
            f"过渡区排除 {alignment_quality.get('transition_guard_excluded_rows', 0)} 行，"
            f"歧义区间排除 {alignment_quality.get('ambiguous_interval_rows', 0)} 行。"
        )
        if alignment_status == "error":
            st.error(alignment_message)
        elif alignment_status == "warning":
            st.warning(alignment_message)
        else:
            st.success(alignment_message)
        with st.expander("时间戳与标签对齐质检"):
            st.json(alignment_quality)

    if virtual_evaluation:
        confusion = virtual_evaluation.get("confusion_matrix", {})
        confidence_intervals = virtual_evaluation.get(
            "metric_confidence_intervals_95", {}
        )
        agent_interpretation = virtual_evaluation.get("agent_interpretation", {})
        result_rows = [
            {
                "指标": "Precision",
                "数值": evaluation_metrics.get("precision"),
            },
            {"指标": "Recall", "数值": evaluation_metrics.get("recall")},
            {"指标": "F1", "数值": evaluation_metrics.get("f1")},
            {"指标": "Accuracy", "数值": evaluation_metrics.get("accuracy")},
            {
                "指标": "Precision 95% CI",
                "数值": confidence_intervals.get("precision_wilson"),
            },
            {
                "指标": "Recall 95% CI",
                "数值": confidence_intervals.get("recall_wilson"),
            },
            {"指标": "TP / FP", "数值": f"{confusion.get('tp', 0)} / {confusion.get('fp', 0)}"},
            {"指标": "FN / TN", "数值": f"{confusion.get('fn', 0)} / {confusion.get('tn', 0)}"},
        ]
        for row in result_rows:
            value = row["数值"]
            if isinstance(value, (list, tuple)):
                row["数值"] = " - ".join(f"{float(item):.4f}" for item in value)
            elif isinstance(value, (int, float)):
                row["数值"] = f"{float(value):.4f}"
            elif value is None:
                row["数值"] = "NA"
            else:
                row["数值"] = str(value)
        st.dataframe(pd.DataFrame(result_rows), width="stretch", hide_index=True)
        if agent_interpretation:
            st.info(agent_interpretation.get("conclusion", ""))
            with st.expander("Agent 证据与复查建议"):
                for evidence in agent_interpretation.get("evidence", []):
                    st.write(f"- {evidence}")
                for check in agent_interpretation.get("recommended_checks", []):
                    st.write(f"- {check}")
        per_scenario = virtual_evaluation.get("per_scenario", {})
        if per_scenario:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "场景": value.get("label_zh", scenario),
                            "有效窗口": value.get("samples", 0),
                            "检出窗口": value.get("predicted_anomalies", 0),
                            "检出率": value.get("detection_rate"),
                            "实验次数": value.get("experiment_runs", 0),
                            "运行均值": value.get("run_detection_rate_mean"),
                            "运行标准差": value.get("run_detection_rate_stdev"),
                            "检出率 95% CI": value.get(
                                "pooled_detection_rate_wilson_95"
                            ),
                        }
                        for scenario, value in per_scenario.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        per_severity = virtual_evaluation.get("per_severity", {})
        if per_severity:
            st.markdown("#### 分强度结果")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "场景": value.get("label_zh", key),
                            "强度": value.get("severity"),
                            "有效窗口": value.get("samples", 0),
                            "实验次数": value.get("experiment_runs", 0),
                            "检出率": value.get("detection_rate"),
                            "运行均值": value.get("run_detection_rate_mean"),
                            "运行标准差": value.get("run_detection_rate_stdev"),
                        }
                        for key, value in per_severity.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        st.download_button(
            "导出虚拟故障评估 JSON",
            data=json.dumps(virtual_evaluation, ensure_ascii=False, indent=2),
            file_name="virtual_5g_fault_evaluation.json",
            mime="application/json",
            key="download_virtual_5g_fault_evaluation",
        )
    else:
        st.info("尚无完成的正常与故障实验窗口，评估指标保持锁定。")
    st.caption(
        "这里的标签来自受控虚拟射频注入，只验证虚拟实验检测器；"
        "不会替代模型 A/B1/B2 的原始数据集标签或商用网络告警。"
    )

    st.subheader("虚拟摄像头与视觉 Agent")
    camera_columns = st.columns(5)
    camera_columns[0].metric(
        "虚拟摄像头",
        "运行中" if camera_runtime.get("running") else "未运行",
    )
    camera_columns[1].metric(
        "MediaMTX",
        "正常" if camera_runtime.get("mediamtx_alive") else "未运行",
    )
    camera_columns[2].metric(
        "FFmpeg",
        "正常" if camera_runtime.get("ffmpeg_alive") else "未运行",
    )
    camera_columns[3].metric(
        "画面",
        (
            f"{camera_runtime.get('width')} × {camera_runtime.get('height')}"
            if camera_runtime.get("width") and camera_runtime.get("height")
            else "无数据"
        ),
    )
    camera_columns[4].metric(
        "帧率",
        (
            f"{camera_runtime.get('frame_rate')} FPS"
            if camera_runtime.get("frame_rate")
            else "无数据"
        ),
    )
    if camera_configured:
        st.caption(
            f"当前只读视频源：{camera_readiness.get('safe_source')}；"
            "虚拟摄像头由 640×360、10 FPS 的低内存测试视频驱动。"
        )
    else:
        st.info(
            "请先运行 scripts\\start_virtual_camera.cmd，或在 .env 中配置 AI5G_CAMERA_URL。"
        )

    enable_camera_yolo = st.toggle(
        "本次抓拍同时启用通用 YOLO",
        value=False,
        key="virtual_camera_enable_yolo",
        help="默认只运行 OpenCV 质量与变化检查，以减少 GPU 和内存占用。",
    )
    if st.button(
        "抓拍并运行视觉 Agent",
        key="inspect_virtual_camera",
        width="stretch",
        disabled=not camera_configured,
    ):
        try:
            with st.spinner("正在抓取一帧并执行证据审查与报告生成..."):
                camera_snapshot = capture_virtual_camera_snapshot()
                camera_state = run_diagnosis(
                    image_path=camera_snapshot.path,
                    run_yolo=enable_camera_yolo,
                )
            st.session_state["virtual_camera_snapshot"] = (
                camera_snapshot.model_dump()
            )
            st.session_state["virtual_camera_diagnosis"] = camera_state
            st.success("虚拟摄像头抓拍和视觉 Agent 诊断完成。")
        except Exception as error:
            st.error(f"虚拟摄像头巡检失败：{error}")

    camera_snapshot = st.session_state.get("virtual_camera_snapshot")
    camera_state = st.session_state.get("virtual_camera_diagnosis")
    if camera_snapshot and camera_state:
        camera_summary = camera_state.get("vision_summary") or {}
        camera_quality = camera_summary.get("quality", {})
        camera_report = camera_state["report"]
        camera_result_columns = st.columns(4)
        camera_result_columns[0].metric(
            "OpenCV 质量分", camera_quality.get("quality_score", "无数据")
        )
        camera_result_columns[1].metric(
            "质量状态",
            VISION_STATUS_LABELS.get(
                camera_quality.get("quality_status"), "未知"
            ),
        )
        camera_result_columns[2].metric(
            "目标数", camera_summary.get("detection_count", 0)
        )
        camera_result_columns[3].metric(
            "Agent 结论", camera_report.diagnostic_status
        )
        image_columns = st.columns(2)
        image_columns[0].image(
            camera_snapshot["path"],
            caption="虚拟摄像头原始抓拍",
            width="stretch",
        )
        annotated_path = camera_state.get("annotated_image_path")
        if annotated_path:
            image_columns[1].image(
                annotated_path,
                caption="OpenCV / YOLO 标注结果",
                width="stretch",
            )
        with st.expander("查看视觉 Agent 证据与报告"):
            st.write("工具链：" + " → ".join(camera_state.get("tool_trace", [])))
            st.json(camera_report.model_dump(mode="json"))

    model_rows = [
        {
            "分析能力": "KPI A/B1/B2",
            "制品状态": "就绪" if all(path.exists() for path in CORE_MODEL_FILES) else "不完整",
            "外部验证": "按各模型报告边界",
        },
        {
            "分析能力": "OpenCV 图像质检",
            "制品状态": "就绪",
            "外部验证": "需要现场正常参考帧",
        },
        {
            "分析能力": "烟火专用 YOLO",
            "制品状态": "就绪" if FIRE_SMOKE_MODEL_PATH.exists() else "待训练",
            "外部验证": "未开始",
        },
        {
            "分析能力": "烟火公开集评估报告",
            "制品状态": "已生成" if FIRE_SMOKE_TRAINING_PATH.exists() else "待训练后生成",
            "外部验证": "不能替代现场指标",
        },
    ]
    st.subheader("分析链路状态")
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
    st.caption(
        "服务接口：http://127.0.0.1:8000；接口文档：http://127.0.0.1:8000/docs。"
        "所有设备连接均按只读权限设计。"
    )

with history_tab:
    history = list_diagnoses()
    if not history:
        st.info("暂无诊断历史。")
    else:
        history_frame = pd.DataFrame(history)
        history_frame["risk_level"] = history_frame["risk_level"].map(RISK_LABELS)
        st.dataframe(history_frame, width="stretch", hide_index=True)
        report_id = st.selectbox("查看报告", [item["report_id"] for item in history])
        selected = get_diagnosis(report_id)
        if selected:
            st.json(selected)
