from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


RiskLevel = Literal["low", "medium", "high", "critical"]
DiagnosticStatus = Literal["supported", "provisional", "insufficient_evidence"]
GroundTruthStatus = Literal["available", "partial", "unavailable", "not_applicable"]


class DiagnosisHypothesis(BaseModel):
    fault_type: str
    display_name: str
    confidence: float = Field(ge=0, le=1)
    supporting_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    report_id: str
    created_at: datetime
    risk_score: float = Field(ge=0, le=100)
    risk_level: RiskLevel
    summary: str
    fault_types: list[str]
    evidence: list[str]
    recommended_checks: list[str]
    recommended_actions: list[str]
    tool_trace: list[str]
    diagnostic_status: DiagnosticStatus = "provisional"
    confidence: float = Field(default=0.0, ge=0, le=1)
    confidence_policy: str = "triage heuristic; not a calibrated fault probability"
    calibration_status: str = "uncalibrated"
    joint_evidence_strength: float = Field(default=0.0, ge=0, le=1)
    fusion_method: str = "not_available"
    event_context: dict[str, Any] = Field(default_factory=dict)
    correlation: dict[str, Any] = Field(default_factory=dict)
    modality_evidence: dict[str, Any] = Field(default_factory=dict)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    conflict_matrix_version: str = "not_available"
    ground_truth_status: GroundTruthStatus = "unavailable"
    hypotheses: list[DiagnosisHypothesis] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    evidence_sources: list[dict[str, str]] = Field(default_factory=list)
    kpi_summary: dict[str, Any] | None = None
    vision_summary: dict[str, Any] | None = None
    knowledge_entries: list[dict[str, Any]] = Field(default_factory=list)


ReviewDecision = Literal["confirmed_fault", "false_alarm", "uncertain"]
ReviewQueueType = Literal["priority_candidate", "evaluation_sample", "external"]


class ModelAReview(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    candidate_id: str = Field(min_length=4, max_length=64)
    base_station: str = Field(min_length=1, max_length=128)
    sector: str = Field(min_length=1, max_length=64)
    candidate_timestamp: datetime
    model_prediction: Literal[0, 1]
    model_score: float
    candidate_type: str = Field(min_length=1, max_length=128)
    queue_type: ReviewQueueType
    sampling_weight: float = Field(default=1.0, gt=0)
    review_decision: ReviewDecision
    confirmed_fault_type: str | None = Field(default=None, max_length=128)
    label_source: str = Field(min_length=1, max_length=128)
    alarm_id: str | None = Field(default=None, max_length=256)
    evidence_reference: str | None = Field(default=None, max_length=1000)
    review_notes: str | None = Field(default=None, max_length=4000)
    reviewer: str = Field(min_length=1, max_length=128)
    reviewed_at: datetime
    source_snapshot: dict[str, Any]

    @model_validator(mode="after")
    def validate_fault_type(self) -> "ModelAReview":
        if self.review_decision == "confirmed_fault" and not self.confirmed_fault_type:
            raise ValueError("confirmed_fault_type is required for a confirmed fault")
        if self.review_decision != "confirmed_fault":
            self.confirmed_fault_type = None
        return self

    @property
    def ground_truth_label(self) -> int | None:
        if self.review_decision == "confirmed_fault":
            return 1
        if self.review_decision == "false_alarm":
            return 0
        return None
