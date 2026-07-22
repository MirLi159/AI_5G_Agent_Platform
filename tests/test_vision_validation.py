import json

from src.vision_validation import audit_vision_validation_sources


def test_visual_source_audit_enforces_license_and_site_validation_boundaries(
    tmp_path,
) -> None:
    ready = tmp_path / "approved"
    ready.mkdir()
    (ready / "frame.jpg").write_bytes(b"test")
    (ready / "labels.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    registry = {
        "version": "test",
        "policy": {"field_claim_requires_target_site_data": True},
        "sources": [
            {
                "id": "approved",
                "title": "Approved source",
                "role": "external_test",
                "license_status": "verified",
                "usage_status": "approved",
                "local_path": str(ready),
            },
            {
                "id": "unknown_license",
                "title": "Unknown license",
                "role": "hard_negative",
                "license_status": "unverified",
                "usage_status": "quarantine",
                "local_path": str(tmp_path / "quarantine"),
            },
        ],
        "safe_drills": [],
    }
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    result = audit_vision_validation_sources(
        registry_path,
        report_path=tmp_path / "report.json",
        markdown_path=tmp_path / "report.md",
    )

    by_id = {item["id"]: item for item in result["sources"]}
    assert by_id["approved"]["readiness"] == "ready"
    assert by_id["approved"]["inventory"]["media_files"] == 1
    assert by_id["approved"]["inventory"]["annotation_files"] == 1
    assert by_id["unknown_license"]["readiness"] == "quarantined_license_review"
    assert "target-site" in result["scientific_boundary"]
