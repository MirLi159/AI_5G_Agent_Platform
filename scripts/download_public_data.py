import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    "oai_ran_kpm": {
        "url": "https://zenodo.org/records/17935683/files/OAI_RAN_KPM_dataset-main.zip?download=1",
        "path": PROJECT_ROOT
        / "data"
        / "external"
        / "oai_ran_kpm"
        / "OAI_RAN_KPM_dataset-main.zip",
        "algorithm": "md5",
        "digest": "4ae41a600da46a499f6cfe5e42ac1053",
    },
    "yolo11n": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        "path": PROJECT_ROOT / "models" / "yolo11n.pt",
        "algorithm": "sha256",
        "digest": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    },
    "yolo_demo_image": {
        "url": "https://ultralytics.com/images/bus.jpg",
        "path": PROJECT_ROOT / "data" / "external" / "yolo_demo" / "bus.jpg",
        "algorithm": "sha256",
        "digest": "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63",
    },
}


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_asset(name: str, asset: dict) -> Path:
    path = asset["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and file_digest(path, asset["algorithm"]) == asset["digest"]:
        print(f"Verified existing asset: {name}")
        return path

    request = urllib.request.Request(
        asset["url"], headers={"User-Agent": "AI_5G reproducible setup"}
    )
    temporary_path = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response:
        with temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)

    actual_digest = file_digest(temporary_path, asset["algorithm"])
    if actual_digest != asset["digest"]:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(
            f"Checksum mismatch for {name}: {actual_digest} != {asset['digest']}"
        )
    temporary_path.replace(path)
    print(f"Downloaded and verified: {name}")
    return path


def main() -> None:
    downloaded = {
        name: download_asset(name, asset) for name, asset in ASSETS.items()
    }
    oai_zip = downloaded["oai_ran_kpm"]
    extract_root = oai_zip.parent
    if not list(extract_root.rglob("*.xlsx")):
        with zipfile.ZipFile(oai_zip) as archive:
            archive.extractall(extract_root)
        print("Extracted OAI RAN KPM dataset")


if __name__ == "__main__":
    main()
