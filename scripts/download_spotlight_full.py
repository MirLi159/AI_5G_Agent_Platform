import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import gdown
import requests


DEFAULT_OUTPUT = Path(r"D:\Codex\work\spotlight_full")
GOOGLE_DRIVE_FOLDER_ID = "1x7WnU6q9EodacUdh3iXRmi9FWrMD3rME"
EXPECTED_ANOMALY_CSV = 32
EXPECTED_BASELINE_ZIP = 57


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_file(path: Path, content_suffix: str | None = None) -> bool:
    if not path.exists() or path.stat().st_size < 1000:
        return False
    suffix = (content_suffix or path.suffix).lower()
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(path) as archive:
                return (
                    set(archive.namelist()) == {"platform.csv", "radio.csv"}
                    and archive.testzip() is None
                )
        except zipfile.BadZipFile:
            return False
    with path.open("rb") as source:
        header = source.readline()
    return b"timestamp" in header and b"anomaly" in header


def _is_complete(root: Path) -> bool:
    anomaly_files = list((root / "Anomaly").rglob("*.csv"))
    baseline_files = list((root / "Baseline").rglob("*.zip"))
    return (
        len(anomaly_files) == EXPECTED_ANOMALY_CSV
        and len(baseline_files) == EXPECTED_BASELINE_ZIP
        and all(_valid_file(path) for path in [*anomaly_files, *baseline_files])
    )


def _download_direct(file_id: str, target: Path) -> None:
    url = (
        "https://drive.usercontent.google.com/download"
        f"?id={file_id}&export=download&confirm=t"
    )
    temporary = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    output.write(chunk)
    if not _valid_file(temporary, target.suffix):
        temporary.unlink(missing_ok=True)
        raise RuntimeError("downloaded file failed integrity checks")
    temporary.replace(target)


def download_spotlight(root: Path, retries: int = 15) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if _is_complete(root):
        print(f"SpotLight dataset is already complete: {root}")
        return

    files = gdown.download_folder(
        id=GOOGLE_DRIVE_FOLDER_ID,
        output=str(root),
        quiet=True,
        use_cookies=False,
        skip_download=True,
    )
    if len(files) != EXPECTED_ANOMALY_CSV + EXPECTED_BASELINE_ZIP:
        raise RuntimeError(f"Official folder listed {len(files)} files, expected 89")

    pending = [item for item in files if not _valid_file(Path(item.local_path))]
    for index, item in enumerate(pending, start=1):
        target = Path(item.local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, retries + 1):
            try:
                print(f"[{index}/{len(pending)}] {item.path}")
                _download_direct(item.id, target)
                break
            except Exception as error:
                if attempt == retries:
                    raise RuntimeError(f"Could not download {item.path}") from error
                print(f"Retry {attempt}/{retries}: {type(error).__name__}: {error}")
                time.sleep(min(attempt * 5, 30))
    if not _is_complete(root):
        raise RuntimeError("SpotLight file count or integrity validation failed")


def write_manifest(root: Path) -> Path:
    files = sorted(
        [*(root / "Anomaly").rglob("*.csv"), *(root / "Baseline").rglob("*.zip")]
    )
    manifest = {
        "official_source": (
            "https://drive.google.com/drive/folders/"
            + GOOGLE_DRIVE_FOLDER_ID
        ),
        "root": str(root),
        "expected_files": EXPECTED_ANOMALY_CSV + EXPECTED_BASELINE_ZIP,
        "actual_files": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "files": [
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ],
    }
    output = root / "manifest.sha256.json"
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--retries", type=int, default=15)
    arguments = parser.parse_args()
    download_spotlight(arguments.output, arguments.retries)
    manifest = write_manifest(arguments.output)
    print(f"Downloaded and verified SpotLight dataset: {manifest}")


if __name__ == "__main__":
    main()
