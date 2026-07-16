from datetime import datetime

from src.database import get_diagnosis, list_diagnoses, save_diagnosis
from src.fault_knowledge import get_fault_entry, search_knowledge
from src.schemas import DiagnosisReport


def test_knowledge_search_ranks_interference_first() -> None:
    results = search_knowledge("RSRP正常但是SINR很低，存在强干扰")
    assert results[0]["fault_type"] == "interference"
    assert results[0]["retrieval_score"] > 0
    assert get_fault_entry("weak_coverage")["display_name"] == "弱覆盖"


def test_sqlite_round_trip(tmp_path) -> None:
    database_path = tmp_path / "test.db"
    report = DiagnosisReport(
        report_id="DIA-TEST-001",
        created_at=datetime.now().astimezone(),
        risk_score=45,
        risk_level="high",
        summary="测试报告",
        fault_types=["interference"],
        evidence=["SINR低"],
        recommended_checks=["检查频谱"],
        recommended_actions=["优化频点"],
        tool_trace=["test"],
    )
    save_diagnosis(report, database_path)
    assert list_diagnoses(path=database_path)[0]["report_id"] == report.report_id
    restored = get_diagnosis(report.report_id, database_path)
    assert restored["summary"] == "测试报告"
