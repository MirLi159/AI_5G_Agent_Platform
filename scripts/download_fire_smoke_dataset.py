import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "sayedgamal99/smoke-fire-detection-yolo?datasetVersionNumber=1"
)
ARCHIVE_MANIFEST_PATH = PROJECT_ROOT / "reports" / "fire_smoke_archive_manifest.json"


def verify_archive(archive: Path) -> dict:
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    with zipfile.ZipFile(archive) as handle:
        bad_member = handle.testzip()
        member_count = len(handle.infolist())
    report = {
        "source": DATASET_URL,
        "archive": str(archive.resolve()),
        "size_bytes": archive.stat().st_size,
        "sha256": digest.hexdigest(),
        "zip_member_count": member_count,
        "bad_member": bad_member,
        "integrity_status": "pass" if bad_member is None else "fail",
    }
    ARCHIVE_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE_MANIFEST_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if bad_member is not None:
        raise zipfile.BadZipFile(f"Corrupt ZIP member: {bad_member}")
    return report


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        handle.extractall(destination)


def download(url: str, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(archive.suffix + ".part")
    existing = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        append = existing > 0 and response.status_code == 206
        mode = "ab" if append else "wb"
        with partial.open(mode) as output:
            for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    output.write(chunk)
    partial.replace(archive)


def parse_args() -> argparse.Namespace:
    default_root = Path(
        os.getenv("AI5G_FIRE_DATA_ROOT", r"D:\Codex\work\fire_smoke")
    )
    parser = argparse.ArgumentParser(description="Download the public CC0 D-Fire dataset.")
    parser.add_argument("--output", type=Path, default=default_root)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive = args.archive or args.output.parent / "dfire_yolo.zip"
    if not args.skip_download:
        download(DATASET_URL, archive)
    if not archive.exists():
        raise FileNotFoundError(archive)
    report = verify_archive(archive)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.verify_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    safe_extract(archive, args.output)
    print(f"Dataset extracted to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
