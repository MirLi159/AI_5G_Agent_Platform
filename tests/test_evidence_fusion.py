from src.evidence_fusion import fuse_evidence


def _kpi_summary() -> dict:
    return {
        "model_key": "model_a",
        "rows": 100,
        "fused_anomaly_count": 20,
        "fault_counts": {"resource_congestion_candidate": 20},
    }


def _vision_summary(*, quality_flags: list[str] | None = None) -> dict:
    return {
        "model_scope": "specialized_fire_smoke",
        "site_validation_status": "completed",
        "domain_alerts": ["fire_or_smoke"],
        "detections": [{"class_name": "smoke", "confidence": 0.8}],
        "quality": {
            "quality_score": 100,
            "quality_flags": quality_flags or [],
        },
    }


def _event_context(*, vision_site: str = "site-01") -> dict:
    return {
        "kpi": {
            "site_id": "site-01",
            "window_start": "2026-07-19T10:00:00+08:00",
            "window_end": "2026-07-19T10:05:00+08:00",
        },
        "vision": {
            "site_id": vision_site,
            "captured_at": "2026-07-19T10:02:00+08:00",
        },
    }


def test_aligned_modalities_receive_auditable_cross_modal_boost() -> None:
    fused = fuse_evidence(_kpi_summary(), _vision_summary(), _event_context())

    effective = [
        fused["modality_evidence"][name]["effective_strength"]
        for name in ("kpi", "vision")
    ]
    assert fused["correlation"]["status"] == "matched"
    assert fused["fusion_method"] == "aligned_reliability_weighted_noisy_or"
    assert fused["joint_evidence_strength"] > max(effective)
    assert fused["calibration_status"] == "evidence_strength_only_not_fault_probability"


def test_site_mismatch_blocks_cross_modal_boost_and_records_conflict() -> None:
    fused = fuse_evidence(
        _kpi_summary(), _vision_summary(), _event_context(vision_site="site-02")
    )

    effective = [
        fused["modality_evidence"][name]["effective_strength"]
        for name in ("kpi", "vision")
    ]
    assert fused["correlation"]["status"] == "mismatch"
    assert not fused["correlation"]["fusion_allowed"]
    assert fused["fusion_method"] == "independent_modalities_no_cross_modal_boost"
    assert fused["joint_evidence_strength"] == max(effective)
    assert "site_mismatch" in {item["id"] for item in fused["conflicts"]}


def test_image_quality_conflict_reduces_vision_reliability() -> None:
    clean = fuse_evidence(_kpi_summary(), _vision_summary(), _event_context())
    degraded = fuse_evidence(
        _kpi_summary(),
        _vision_summary(quality_flags=["blur"]),
        _event_context(),
    )

    assert (
        degraded["modality_evidence"]["vision"]["reliability"]
        < clean["modality_evidence"]["vision"]["reliability"]
    )
    assert "vision_quality_with_alert" in {
        item["id"] for item in degraded["conflicts"]
    }


def test_missing_alignment_metadata_does_not_create_cross_modal_confidence() -> None:
    fused = fuse_evidence(_kpi_summary(), _vision_summary(), None)

    assert fused["correlation"]["status"] == "unknown"
    assert not fused["correlation"]["fusion_allowed"]
    assert fused["fusion_method"] == "independent_modalities_no_cross_modal_boost"
