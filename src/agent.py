import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import cv2
from langgraph.graph import END, START, StateGraph

from src.database import save_diagnosis
from src.agent_evidence import assess_diagnostic_evidence
from src.fault_knowledge import entries_for_faults
from src.kpi_analysis import analyze_kpi_file
from src.model_router import detect_model_from_file
from src.report_generator import REPORTS_DIR, create_report, save_report
from src.schemas import DiagnosisReport
from src.vision_inspector import VisionInspector, load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VISION_INSPECTOR = VisionInspector()


class AgentState(TypedDict, total=False):
    kpi_path: str | None
    image_path: str | None
    run_yolo: bool
    event_context: dict
    kpi_model: str | None
    kpi_summary: dict | None
    vision_summary: dict | None
    annotated_image_path: str | None
    knowledge_entries: list[dict]
    evidence_assessment: dict
    tool_trace: list[str]
    report: DiagnosisReport
    report_paths: dict


def _trace(state: AgentState, tool_name: str) -> list[str]:
    return [*state.get("tool_trace", []), tool_name]


def _isoformat(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _with_kpi_context(state: AgentState, result, path: str) -> dict:
    context = deepcopy(state.get("event_context") or {})
    inferred: dict = {"source_id": str(path), "source_kind": "kpi_csv"}
    for column in ["timestamp", "datetime", "time"]:
        if column in result.columns:
            values = result[column].dropna()
            if not values.empty:
                inferred["window_start"] = _isoformat(values.min())
                inferred["window_end"] = _isoformat(values.max())
            break
    for column, target in [("base_station", "site_id"), ("sector", "cell_id")]:
        if column in result.columns:
            values = result[column].dropna().astype(str).unique()
            if len(values) == 1:
                inferred[target] = str(values[0])
    if "run_id" in result.columns:
        values = result["run_id"].dropna().astype(str).unique()
        if len(values) == 1:
            inferred["run_id"] = str(values[0])
    context["kpi"] = {**inferred, **dict(context.get("kpi") or {})}
    return context


def _with_vision_context(state: AgentState, path: str) -> dict:
    context = deepcopy(state.get("event_context") or {})
    source = Path(path)
    inferred = {
        "source_id": str(source),
        "source_kind": "image_file",
    }
    if source.exists():
        inferred["captured_at"] = datetime.fromtimestamp(
            source.stat().st_mtime
        ).astimezone().isoformat()
    context["vision"] = {**inferred, **dict(context.get("vision") or {})}
    return context


def select_kpi_model_node(state: AgentState) -> dict:
    selected = detect_model_from_file(state["kpi_path"])
    return {
        "kpi_model": selected,
        "tool_trace": _trace(state, "select_kpi_model"),
    }


def _analyze_selected_model(state: AgentState, model_key: str) -> dict:
    summary, result = analyze_kpi_file(state["kpi_path"], model_key=model_key)
    return {
        "kpi_summary": summary,
        "event_context": _with_kpi_context(state, result, state["kpi_path"]),
        "tool_trace": _trace(state, f"analyze_{model_key}"),
    }


def analyze_model_a_node(state: AgentState) -> dict:
    return _analyze_selected_model(state, "model_a")


def analyze_model_b1_node(state: AgentState) -> dict:
    return _analyze_selected_model(state, "model_b1")


def analyze_model_b2_node(state: AgentState) -> dict:
    return _analyze_selected_model(state, "model_b2")


def inspect_image_node(state: AgentState) -> dict:
    image = load_image(state["image_path"])
    event_context = _with_vision_context(state, state["image_path"])
    inspect_options = (
        {"run_yolo": state["run_yolo"]}
        if "run_yolo" in state
        else {}
    )
    summary, annotated = VISION_INSPECTOR.inspect(image, **inspect_options)
    summary = {**summary, "source_metadata": event_context["vision"]}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"vision-{uuid4().hex[:10]}.jpg"
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated image: {output_path}")
    return {
        "vision_summary": summary,
        "event_context": event_context,
        "annotated_image_path": str(output_path),
        "tool_trace": _trace(state, "inspect_image"),
    }


def retrieve_knowledge_node(state: AgentState) -> dict:
    fault_types = list((state.get("kpi_summary") or {}).get("fault_types", []))
    vision = state.get("vision_summary") or {}
    if vision.get("quality", {}).get("quality_flags"):
        fault_types.append("image_quality_low")
    fault_types.extend(vision.get("domain_alerts", []))
    fault_types = list(dict.fromkeys(fault_types))
    entries = entries_for_faults(fault_types) if fault_types else []
    return {
        "knowledge_entries": entries,
        "tool_trace": _trace(state, "search_fault_knowledge"),
    }


def assess_evidence_node(state: AgentState) -> dict:
    assessment = assess_diagnostic_evidence(
        state.get("kpi_summary"),
        state.get("vision_summary"),
        state.get("knowledge_entries", []),
        state.get("event_context"),
    )
    return {
        "evidence_assessment": assessment,
        "tool_trace": _trace(state, "assess_evidence"),
    }


def generate_report_node(state: AgentState) -> dict:
    trace = _trace(state, "generate_report")
    report = create_report(
        state.get("kpi_summary"),
        state.get("vision_summary"),
        trace,
        state.get("knowledge_entries", []),
        state.get("evidence_assessment"),
    )
    return {"report": report, "tool_trace": trace}


def save_history_node(state: AgentState) -> dict:
    trace = _trace(state, "save_diagnosis_history")
    report = state["report"].model_copy(update={"tool_trace": trace})
    save_diagnosis(report)
    return {
        "report": report,
        "report_paths": save_report(report),
        "tool_trace": trace,
    }


def route_start(state: AgentState) -> str:
    return "kpi" if state.get("kpi_path") else "vision"


def route_selected_model(state: AgentState) -> str:
    return str(state["kpi_model"])


def route_after_kpi(state: AgentState) -> str:
    return "vision" if state.get("image_path") else "knowledge"


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("select_kpi_model", select_kpi_model_node)
    graph.add_node("analyze_model_a", analyze_model_a_node)
    graph.add_node("analyze_model_b1", analyze_model_b1_node)
    graph.add_node("analyze_model_b2", analyze_model_b2_node)
    graph.add_node("inspect_image", inspect_image_node)
    graph.add_node("retrieve_knowledge", retrieve_knowledge_node)
    graph.add_node("assess_evidence", assess_evidence_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("save_history", save_history_node)

    graph.add_conditional_edges(
        START,
        route_start,
        {"kpi": "select_kpi_model", "vision": "inspect_image"},
    )
    graph.add_conditional_edges(
        "select_kpi_model",
        route_selected_model,
        {
            "model_a": "analyze_model_a",
            "model_b1": "analyze_model_b1",
            "model_b2": "analyze_model_b2",
        },
    )
    for node in ["analyze_model_a", "analyze_model_b1", "analyze_model_b2"]:
        graph.add_conditional_edges(
            node,
            route_after_kpi,
            {"vision": "inspect_image", "knowledge": "retrieve_knowledge"},
        )
    graph.add_edge("inspect_image", "retrieve_knowledge")
    graph.add_edge("retrieve_knowledge", "assess_evidence")
    graph.add_edge("assess_evidence", "generate_report")
    graph.add_edge("generate_report", "save_history")
    graph.add_edge("save_history", END)
    return graph.compile()


AGENT = build_agent()


def run_diagnosis(
    kpi_path: str | Path | None = None,
    image_path: str | Path | None = None,
    *,
    run_yolo: bool | None = None,
    event_context: dict | None = None,
) -> AgentState:
    if kpi_path is None and image_path is None:
        raise ValueError("At least one KPI file or image is required")
    initial: AgentState = {
        "kpi_path": str(kpi_path) if kpi_path else None,
        "image_path": str(image_path) if image_path else None,
        "event_context": deepcopy(event_context or {}),
        "tool_trace": [],
    }
    if run_yolo is not None:
        initial["run_yolo"] = run_yolo
    return AGENT.invoke(initial)


def main() -> None:
    state = run_diagnosis(
        PROJECT_ROOT / "data" / "processed" / "live_pm_ui_sample.csv",
        PROJECT_ROOT / "data" / "external" / "yolo_demo" / "bus.jpg",
    )
    print(json.dumps(state["report"].model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(json.dumps(state["report_paths"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
