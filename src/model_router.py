from pathlib import Path

import pandas as pd

from src.live_pm_adapter import NORMALIZED_COLUMNS, RAW_COLUMN_MAP
from src.shield_adapter import FEATURE_COLUMNS as SHIELD_FEATURES


MODEL_LABELS = {
    "model_a": "模型 A：商用现网 KPI 无监督异常检测",
    "model_b1": "模型 B1：SpotLight 异常检测与来源分类",
    "model_b2": "模型 B2：SHIELD LSTM 干扰识别",
}


def detect_model_from_columns(columns: list[str] | pd.Index) -> str:
    names = {str(name) for name in columns}
    if set(SHIELD_FEATURES).issubset(names):
        return "model_b2"
    if set(RAW_COLUMN_MAP).issubset(names) or set(NORMALIZED_COLUMNS).issubset(names):
        return "model_a"
    spotlight_prefixes = (
        "gnb_",
        "dumgr_",
        "l1app_",
        "phc2sys_",
        "ptp4l_",
        "platform__",
        "radio__",
        "BHTX_",
        "BHRX_",
        "MHTX_",
        "MHRX_",
    )
    spotlight_columns = sum(
        str(name).startswith(spotlight_prefixes) for name in names
    )
    if "timestamp" in names and spotlight_columns >= 5:
        return "model_b1"
    raise ValueError(
        "无法识别 CSV 类型。需要 Dataset 03 商用 KPI、SpotLight platform "
        "或 SHIELD fused_data 的原始字段；请勿手工改列名。"
    )


def detect_model_from_frame(data: pd.DataFrame) -> str:
    return detect_model_from_columns(data.columns)


def detect_model_from_file(path: str | Path) -> str:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"KPI file not found: {source}")
    return detect_model_from_columns(pd.read_csv(source, nrows=0).columns)
