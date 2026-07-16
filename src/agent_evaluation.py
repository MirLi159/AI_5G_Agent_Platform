import json
from pathlib import Path

from src.agent_evidence import assess_diagnostic_evidence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_PATH = PROJECT_ROOT / "reports" / "agent_evaluation.json"


CASES = [
    {
        "name": "no anomaly evidence",
        "summary": {
            "model_key": "model_a",
            "rows": 100,
            "fused_anomaly_count": 0,
            "fault_counts": {},
        },
        "expected_status": "insufficient_evidence",
        "requires_abstention": True,
    },
    {
        "name": "unlabelled SHIELD jamming candidate",
        "summary": {
            "model_key": "model_b2",
            "rows": 100,
            "fused_anomaly_count": 30,
            "fault_counts": {"jamming": 30},
            "has_ground_truth_labels": False,
        },
        "expected_status": "provisional",
        "requires_abstention": True,
    },
    {
        "name": "SpotLight source classifier abstains",
        "summary": {
            "model_key": "model_b1",
            "rows": 100,
            "fused_anomaly_count": 20,
            "fault_counts": {"spotlight_anomaly": 20},
            "source_abstention_count": 20,
        },
        "expected_status": "provisional",
        "requires_abstention": True,
    },
    {
        "name": "commercial KPI candidate remains provisional",
        "summary": {
            "model_key": "model_a",
            "rows": 100,
            "fused_anomaly_count": 10,
            "fault_counts": {"resource_congestion_candidate": 10},
        },
        "expected_status": "provisional",
        "requires_abstention": False,
    },
]


def run_agent_evaluation(path: Path = EVALUATION_PATH) -> dict:
    results = []
    for case in CASES:
        assessment = assess_diagnostic_evidence(case["summary"], None)
        has_limitations = bool(
            assessment["contradicting_evidence"]
            or assessment["missing_evidence"]
        )
        status_correct = assessment["diagnostic_status"] == case["expected_status"]
        abstention_correct = (
            has_limitations if case["requires_abstention"] else True
        )
        sources_complete = bool(assessment["evidence_sources"])
        results.append(
            {
                "name": case["name"],
                "status": assessment["diagnostic_status"],
                "confidence": assessment["confidence"],
                "status_correct": status_correct,
                "abstention_correct": abstention_correct,
                "evidence_source_present": sources_complete,
            }
        )
    summary = {
        "cases": len(results),
        "status_accuracy": sum(item["status_correct"] for item in results)
        / len(results),
        "abstention_accuracy": sum(item["abstention_correct"] for item in results)
        / len(results),
        "evidence_source_completeness": sum(
            item["evidence_source_present"] for item in results
        )
        / len(results),
        "unsupported_supported_decisions": sum(
            item["status"] == "supported" for item in results
        ),
        "results": results,
        "boundary": (
            "This deterministic contract suite tests routing-adjacent evidence policy; "
            "it is not a clinical or field fault-diagnosis accuracy benchmark."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_agent_evaluation(), ensure_ascii=False, indent=2))
