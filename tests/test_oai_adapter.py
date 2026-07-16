import pytest

from src.oai_kpm_adapter import build_audit, find_source_workbook, load_oai_kpm


def test_oai_workbook_is_cleaned_and_timestamped() -> None:
    try:
        source = find_source_workbook()
    except FileNotFoundError:
        pytest.skip("Optional OAI external dataset is not downloaded")

    data = load_oai_kpm(source)
    audit = build_audit(data, source)
    assert len(data) > 1000
    assert audit["missing_values"] == 0
    assert audit["median_interval_seconds"] == pytest.approx(1.0, abs=0.01)
    assert str(data["timestamp"].dtype).startswith("datetime64")
    assert "Latency" not in data.columns
