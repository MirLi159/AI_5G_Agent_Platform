import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.device_connectors import (
    CameraStreamConnector,
    FileDropKpiConnector,
    HttpKpiConnector,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check one read-only 5G KPI or camera endpoint."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kpi-directory", type=Path)
    group.add_argument("--kpi-url")
    group.add_argument("--camera")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ingestion",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.kpi_directory:
        result = FileDropKpiConnector(args.kpi_directory).collect(args.output_dir)
    elif args.kpi_url:
        connector = HttpKpiConnector(
            args.kpi_url,
            username=os.getenv("AI5G_KPI_USERNAME"),
            password=os.getenv("AI5G_KPI_PASSWORD"),
            verify_tls=os.getenv("AI5G_KPI_VERIFY_TLS", "true").strip().lower()
            not in {"0", "false", "no"},
        )
        result = connector.collect(args.output_dir)
    else:
        result = CameraStreamConnector(args.camera).capture(
            args.output_dir / "camera_snapshot.jpg"
        )
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
