import ast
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


def test_every_plotly_chart_has_an_explicit_unique_key() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    chart_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "plotly_chart"
    ]

    assert chart_calls
    missing_keys = [
        call.lineno
        for call in chart_calls
        if not any(keyword.arg == "key" for keyword in call.keywords)
    ]
    assert not missing_keys, f"plotly_chart calls without key: {missing_keys}"

    literal_keys = [
        keyword.value.value
        for call in chart_calls
        for keyword in call.keywords
        if keyword.arg == "key" and isinstance(keyword.value, ast.Constant)
    ]
    assert len(literal_keys) == len(set(literal_keys))
