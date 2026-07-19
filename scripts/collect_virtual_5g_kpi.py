from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.virtual_5g_adapter import (
    OUTPUT_PATH,
    SUMMARY_PATH,
    Virtual5GKpiCollector,
    persist_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect one evidence-backed KPI snapshot from Open5GS/UERANSIM."
    )
    parser.add_argument(
        "--prometheus-url",
        default="http://127.0.0.1:9090",
        help="Open5GS Prometheus base URL.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=OUTPUT_PATH,
        help="Append-only KPI CSV output path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=SUMMARY_PATH,
        help="Latest snapshot JSON output path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    snapshot = Virtual5GKpiCollector(
        prometheus_url=args.prometheus_url
    ).collect()
    csv_path, summary_path = persist_snapshot(
        snapshot,
        csv_path=args.csv,
        summary_path=args.summary,
    )
    print(json.dumps(snapshot.model_dump(), ensure_ascii=False, indent=2))
    print(f"CSV: {csv_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")
    return 0 if snapshot.quality_status != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
