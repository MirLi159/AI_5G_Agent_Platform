import subprocess
import sys
from pathlib import Path


def test_streamlit_app_loads_without_exceptions() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_streamlit_app.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=script.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
