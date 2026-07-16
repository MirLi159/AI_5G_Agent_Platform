import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_ROOT = PROJECT_ROOT / "data" / "external" / "oai_ran_kpm"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "oai_kpm_clean.csv"
AUDIT_PATH = PROJECT_ROOT / "reports" / "oai_data_audit.json"

COLUMN_MAP = {
    "Register": "register_id",
    "UE.Id": "ue_id",
    "RRU.PrbTotDl": "prb_total_dl",
    "RRU.PrbTotUl": "prb_total_ul",
    "DRB.PdcpSduVolumeDL": "pdcp_sdu_volume_dl",
    "DRB.PdcpSduVolumeUL": "pdcp_sdu_volume_ul",
    "DRB.RlcSduDelayDl": "rlc_sdu_delay_dl",
    "DRB.UEThpDl": "ue_throughput_dl",
    "DRB.UEThpUl": "ue_throughput_ul",
}

MODEL_FEATURES = [
    "prb_total_dl",
    "prb_total_ul",
    "pdcp_sdu_volume_dl",
    "pdcp_sdu_volume_ul",
    "rlc_sdu_delay_dl",
    "ue_throughput_dl",
    "ue_throughput_ul",
]


def find_source_workbook() -> Path:
    workbooks = list(EXTERNAL_ROOT.rglob("*.xlsx"))
    if len(workbooks) != 1:
        raise FileNotFoundError(
            f"Expected one OAI workbook under {EXTERNAL_ROOT}, found {len(workbooks)}"
        )
    return workbooks[0]


def load_oai_kpm(path: Path | None = None) -> pd.DataFrame:
    source = path or find_source_workbook()
    raw = pd.read_excel(source, sheet_name="KPM Metrics")
    raw = raw.dropna(axis="columns", how="all")
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed:")]

    required = {"Latency", *COLUMN_MAP}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing OAI columns: {', '.join(sorted(missing))}")

    # Despite its source name, Latency is an epoch timestamp in microseconds.
    timestamps = pd.to_datetime(raw.pop("Latency"), unit="us", errors="raise")
    data = raw.rename(columns=COLUMN_MAP)
    data.insert(0, "timestamp", timestamps)
    data = data.sort_values("timestamp").reset_index(drop=True)

    if data[MODEL_FEATURES].isna().any().any():
        raise ValueError("OAI model features contain missing values")
    return data


def build_audit(data: pd.DataFrame, source: Path) -> dict:
    intervals = data["timestamp"].diff().dt.total_seconds().dropna()
    return {
        "source_file": str(source),
        "source_doi": "10.5281/zenodo.17935683",
        "license": "CC BY 4.0",
        "rows": len(data),
        "ue_count": int(data["ue_id"].nunique()),
        "start": data["timestamp"].min().isoformat(),
        "end": data["timestamp"].max().isoformat(),
        "duration_seconds": float(
            (data["timestamp"].max() - data["timestamp"].min()).total_seconds()
        ),
        "median_interval_seconds": float(intervals.median()),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "has_fault_labels": False,
    }


def main() -> None:
    source = find_source_workbook()
    data = load_oai_kpm(source)
    audit = build_audit(data, source)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(json.dumps(audit, indent=2))
    print(f"Clean data: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
