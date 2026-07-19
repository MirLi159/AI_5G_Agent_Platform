import subprocess
import sys
import types
from pathlib import Path

import pandas as pd

from src.kpi_analysis import analyze_kpi_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_agent_and_api_import_without_loading_torch() -> None:
    result = _run_isolated(
        "import sys; import src.agent; import src.api; "
        "assert 'torch' not in sys.modules; "
        "assert 'ultralytics' not in sys.modules"
    )

    assert result.returncode == 0, result.stderr


def test_opencv_only_inspection_does_not_load_torch() -> None:
    result = _run_isolated(
        "import sys, numpy as np; "
        "from src.vision_inspector import VisionInspector; "
        "summary, _ = VisionInspector().inspect("
        "np.full((360, 640, 3), 100, dtype=np.uint8), run_yolo=False); "
        "assert summary['yolo_enabled'] is False; "
        "assert 'torch' not in sys.modules; "
        "assert 'ultralytics' not in sys.modules"
    )

    assert result.returncode == 0, result.stderr


def test_model_b2_dispatch_is_lazy(monkeypatch) -> None:
    fake_model_b2 = types.ModuleType("src.model_b2")

    def fake_score(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result["ml_is_anomaly"] = [0, 1]
        result["predicted_fault_type"] = ["normal", "jamming"]
        return result

    fake_model_b2.score_model_b2_frame = fake_score
    monkeypatch.setitem(sys.modules, "src.model_b2", fake_model_b2)

    summary, result = analyze_kpi_data(
        pd.DataFrame({"feature": [0.0, 1.0]}),
        model_key="model_b2",
    )

    assert summary["model_key"] == "model_b2"
    assert summary["ml_anomaly_count"] == 1
    assert result["ml_is_anomaly"].tolist() == [0, 1]
