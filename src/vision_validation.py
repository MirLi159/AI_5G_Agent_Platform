from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "config" / "vision_validation_sources.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "vision_validation_readiness.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "vision_validation_readiness.md"
MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mov"}
ANNOTATION_SUFFIXES = {".txt", ".xml", ".json", ".csv"}


def load_vision_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _inventory(path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if not path.exists():
        return {"files": 0, "media_files": 0, "annotation_files": 0}
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        counts["files"] += 1
        suffix = item.suffix.lower()
        if suffix in MEDIA_SUFFIXES:
            counts["media_files"] += 1
        if suffix in ANNOTATION_SUFFIXES:
            counts["annotation_files"] += 1
    return dict(counts)


def _readiness(source: dict[str, Any], exists: bool) -> str:
    usage = source["usage_status"]
    if usage == "quarantine":
        return "quarantined_license_review"
    if usage == "manual_access_only":
        return "blocked_manual_terms"
    if usage == "reference_only":
        return "reference_registered"
    if exists:
        return "ready"
    if usage == "approved_simulation":
        return "approved_not_installed"
    return "approved_not_downloaded"


def audit_vision_validation_sources(
    registry_path: Path = REGISTRY_PATH,
    *,
    report_path: Path = REPORT_PATH,
    markdown_path: Path = MARKDOWN_PATH,
) -> dict[str, Any]:
    registry = load_vision_registry(registry_path)
    rows = []
    for source in registry["sources"]:
        local_path = Path(source["local_path"])
        exists = local_path.exists()
        rows.append(
            {
                **source,
                "local_exists": exists,
                "readiness": _readiness(source, exists),
                "inventory": _inventory(local_path),
            }
        )

    summary = {
        "registry_version": registry["version"],
        "policy": registry["policy"],
        "source_count": len(rows),
        "ready_count": sum(item["readiness"] == "ready" for item in rows),
        "blocked_or_quarantined_count": sum(
            item["readiness"].startswith(("blocked", "quarantined"))
            for item in rows
        ),
        "sources": rows,
        "safe_drills": registry["safe_drills"],
        "scientific_boundary": (
            "Public and synthetic data can validate an engineering prototype. "
            "Only target-site, camera-disjoint data can support an equipment-room "
            "performance claim."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 视觉公开数据与安全演练准备度",
        "",
        "| 数据源 | 用途 | 许可状态 | 本地状态 | 媒体文件 |",
        "|---|---|---|---|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item['title']} | {item['role']} | {item['license_status']} | "
            f"{item['readiness']} | {item['inventory'].get('media_files', 0):,} |"
        )
    lines.extend(
        [
            "",
            "## 科学边界",
            "",
            summary["scientific_boundary"],
            "",
            "## 安全演练",
            "",
            *[
                f"- {item['id']}：{'允许' if item['allowed'] else '禁止'}；{item['method']}"
                for item in registry["safe_drills"]
            ],
            "",
        ]
    )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return summary
