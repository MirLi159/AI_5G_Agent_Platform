import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    app_path = PROJECT_ROOT / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert not app.error
    labels = [tab.label for tab in app.tabs]
    main_labels = [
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
    positions = [labels.index(label) for label in main_labels]
    assert positions == sorted(positions)
    assert {"异常趋势", "特征漂移", "异常小区", "复核队列", "基线对比"}.issubset(
        labels
    )
    assert {"异常行为", "候选重合", "运行效率", "真实标签评估"}.issubset(labels)
    assert {"分类分布", "KPI 数值画像", "候选事件", "方法与边界"}.issubset(labels)
    assert {"复核工作台", "有标签评估", "标签记录"}.issubset(labels)

    reports = app_path.parent / "reports"
    b1_files = [
        reports / "model_b1_scenario_metrics.csv",
        reports / "model_b1_confusion_matrices.csv",
        reports / "model_b1_feature_importance.csv",
        reports / "model_b1_source_metrics.csv",
        reports / "model_b1_source_confusion.csv",
        reports / "model_b1_algorithm_benchmark.csv",
        reports / "model_b1_run_metrics.csv",
        reports / "model_b1_event_metrics.json",
        app_path.parent / "models" / "model_b1_artifact_manifest.json",
    ]
    if all(path.exists() for path in b1_files):
        assert {
            "分场景指标",
            "混淆矩阵",
            "特征解释",
            "来源分类",
            "算法与事件",
            "评估完整性",
            "数据质检",
        }.issubset(labels)


if __name__ == "__main__":
    main()
