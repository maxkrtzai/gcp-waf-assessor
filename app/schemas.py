# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict Pydantic v2 JSON Schemas for Tool Inputs, Tool Outputs, and Agent Contracts.

Enforces explicit structural validation, constrained enums, numeric bounds, and
JSON Schema generation across every tool boundary and ADK 2.0 agent node.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WafPillar = Literal[
    "operational_excellence",
    "security_compliance",
    "reliability",
    "cost_optimization",
    "performance_optimization",
    "sustainability",
]

ALL_WAF_PILLARS: tuple[WafPillar, ...] = (
    "operational_excellence",
    "security_compliance",
    "reliability",
    "cost_optimization",
    "performance_optimization",
    "sustainability",
)

PILLAR_DISPLAY_NAMES: dict[WafPillar, str] = {
    "operational_excellence": "Operational Excellence",
    "security_compliance": "Security, Privacy, and Compliance",
    "reliability": "Reliability",
    "cost_optimization": "Cost Optimization",
    "performance_optimization": "Performance Optimization",
    "sustainability": "Sustainability",
}

PILLAR_WEIGHTS: dict[WafPillar, float] = {
    "security_compliance": 0.22,
    "reliability": 0.20,
    "operational_excellence": 0.17,
    "performance_optimization": 0.15,
    "cost_optimization": 0.14,
    "sustainability": 0.12,
}

GapSeverity = Literal["P0", "P1", "P2", "P3"]

ControlComplianceStatus = Literal[
    "COMPLIANT",
    "PARTIALLY_COMPLIANT",
    "NON_COMPLIANT",
    "NOT_APPLICABLE",
]

ReadinessTier = Literal[
    "PRODUCTION_READY",
    "CONDITIONAL_PASS",
    "AT_RISK",
    "CRITICAL_REWORK_REQUIRED",
]

WorkloadProfile = Literal[
    "general",
    "containers",
    "serverless",
    "data_analytics",
    "ai_ml",
]


# ============================================================================
# Guided Error Schema (Returned to LLM with actionable recovery instructions)
# ============================================================================


class ToolErrorResponse(BaseModel):
    """Structured error contract guiding the LLM on how to recover gracefully."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(
        ...,
        min_length=3,
        max_length=80,
        description="Machine-readable error classification code.",
    )
    message: str = Field(
        ...,
        min_length=5,
        description="Human-readable explanation of what failed.",
    )
    recovery_instructions: str = Field(
        ...,
        min_length=10,
        description="Explicit step-by-step instructions telling the LLM how to correct its call or ask the user.",
    )
    valid_options: list[str] = Field(
        default_factory=list,
        description="Optional list of valid parameter values when validation fails.",
    )


# ============================================================================
# 1. Document Ingestion Schemas
# ============================================================================


class IngestDocumentInput(BaseModel):
    """Strict input schema for `ingest_technical_architecture_document`."""

    model_config = ConfigDict(extra="forbid")

    document_text: str = Field(
        ...,
        min_length=40,
        max_length=250_000,
        description="Raw technical architecture document text (Markdown, plain text, or JSON).",
    )
    document_title: str = Field(
        default="Untitled Architecture Document",
        min_length=3,
        max_length=200,
        description="Short descriptive title of the architecture being assessed.",
    )
    target_environment: Literal["production", "staging", "development"] = Field(
        default="production",
        description="Target deployment environment tier used to calibrate rigor.",
    )

    @field_validator("document_text")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 40:
            raise ValueError(
                "document_text must contain at least 40 non-whitespace characters describing an architecture."
            )
        return cleaned


class ArchitectureInventoryOutput(BaseModel):
    """Strict output schema for `ingest_technical_architecture_document`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    document_id: str = Field(..., description="Deterministic SHA-based document identifier.")
    document_title: str
    target_environment: str
    word_count: int = Field(..., ge=1)
    detected_gcp_services: list[str] = Field(
        default_factory=list,
        description="Canonical Google Cloud services identified in the technical document.",
    )
    detected_workload_profiles: list[WorkloadProfile] = Field(
        default_factory=list,
        description="Workload archetypes present in the architecture (e.g. ai_ml, data_analytics).",
    )
    detected_regions: list[str] = Field(
        default_factory=list,
        description="GCP regions or zones referenced in the document.",
    )
    has_ai_ml_components: bool = Field(
        ...,
        description="True when LLM, Vertex AI, RAG, GPU/TPU, or agentic components are detected.",
    )
    detected_risk_signals: list[str] = Field(
        default_factory=list,
        description="Preliminary high-risk architectural signals spotted deterministically.",
    )
    redacted_preview: str = Field(
        ...,
        description="PII-scrubbed excerpt of the ingested technical specification.",
    )
    sanitized_document_text: str = Field(
        ...,
        description="Full PII-scrubbed document text safe for downstream specialist evaluation.",
    )


# ============================================================================
# 2. WAF Control Checklist Retrieval Schemas
# ============================================================================


class RetrieveChecklistInput(BaseModel):
    """Strict input schema for `retrieve_waf_pillar_control_checklist`."""

    model_config = ConfigDict(extra="forbid")

    pillar: WafPillar = Field(
        ...,
        description="Exact GCP Well-Architected Framework pillar identifier.",
    )
    workload_profile: WorkloadProfile = Field(
        default="general",
        description="Primary workload profile to include specialized controls (e.g. ai_ml).",
    )
    include_ai_ml_perspective: bool = Field(
        default=True,
        description="Whether to include cross-pillar AI/ML & SAIF controls for this pillar.",
    )
    architecture_query: str = Field(
        default="",
        max_length=2000,
        description="Optional architecture summary used to rank controls by vector similarity.",
    )


class WafControlItem(BaseModel):
    """Single GCP Well-Architected Framework control item."""

    model_config = ConfigDict(extra="forbid")

    control_id: str
    pillar: WafPillar
    title: str
    principle: str
    workload_tags: list[str]
    severity_if_missing: GapSeverity
    check_criteria: str
    anti_patterns: list[str]
    gcp_recommendations: str
    reference_doc: str
    relevance_score: float = Field(default=1.0, ge=0.0, le=1.0)


class ChecklistRetrievalOutput(BaseModel):
    """Strict output schema for `retrieve_waf_pillar_control_checklist`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    pillar: WafPillar
    pillar_display_name: str
    controls_count: int = Field(..., ge=1)
    controls: list[WafControlItem]


# ============================================================================
# 3. Pillar Specialist Assessment & Persistence Schemas
# ============================================================================


class GapRecommendationItem(BaseModel):
    """Structured gap analysis and GCP improvement recommendation."""

    model_config = ConfigDict(extra="forbid")

    control_id: str = Field(
        ...,
        description="WAF control ID (e.g., SEC-01, REL-01, COST-04).",
    )
    gap_title: str = Field(
        ...,
        min_length=5,
        description="Concise title of the identified architectural gap.",
    )
    severity: GapSeverity = Field(
        ...,
        description="Priority severity: P0 (critical blocker), P1 (high), P2 (medium), P3 (low).",
    )
    compliance_status: ControlComplianceStatus = Field(
        default="NON_COMPLIANT",
        description="Compliance status of the evaluated WAF control.",
    )
    document_evidence: str = Field(
        ...,
        min_length=5,
        description="Direct quote or specific architectural fact from the technical document evidencing the gap.",
    )
    architectural_risk: str = Field(
        ...,
        min_length=10,
        description="Concrete operational, security, reliability, cost, performance, or carbon risk if unaddressed.",
    )
    recommended_gcp_improvement: str = Field(
        ...,
        min_length=15,
        description="Specific, actionable Google Cloud service, architecture pattern, or IaC/CLI configuration to remediate the gap.",
    )
    target_gcp_services: list[str] = Field(
        default_factory=list,
        description="Google Cloud products involved in the recommended remediation.",
    )


class PillarAssessmentOutput(BaseModel):
    """Strict output schema emitted by each of the 6 WAF Pillar Specialist Agents."""

    model_config = ConfigDict(extra="forbid")

    pillar: WafPillar = Field(..., description="Evaluated GCP WAF pillar.")
    pillar_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Dimension readiness score from 0 (critical gaps) to 100 (exemplary).",
    )
    maturity_summary: str = Field(
        ...,
        min_length=15,
        description="Executive summary of the architecture's posture in this WAF dimension.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Well-architected practices already present in the technical document.",
    )
    identified_gaps: list[GapRecommendationItem] = Field(
        default_factory=list,
        description="All identified gaps with evidence, severity, and concrete GCP improvements.",
    )
    ai_ml_perspective_notes: str = Field(
        default="Not applicable or covered in core controls.",
        description="Assessment notes specific to the GCP WAF AI & ML cross-pillar perspective.",
    )


class PersistGapAssessmentInput(BaseModel):
    """Strict input schema for `persist_dimension_gap_assessment`."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=4, max_length=120)
    document_title: str = Field(default="Architecture Assessment", min_length=3, max_length=200)
    pillar_assessment: PillarAssessmentOutput


class PersistGapAssessmentOutput(BaseModel):
    """Strict output schema for `persist_dimension_gap_assessment`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    record_id: str
    document_id: str
    pillar: WafPillar
    stored_gaps_count: int = Field(..., ge=0)
    pii_redaction_applied: bool = True


# ============================================================================
# 4. Deterministic Composite Scoring Schemas
# ============================================================================


class PillarScoreEntry(BaseModel):
    """Input score summary for one WAF pillar."""

    model_config = ConfigDict(extra="forbid")

    pillar: WafPillar
    score: int = Field(..., ge=0, le=100)
    p0_gaps_count: int = Field(default=0, ge=0)
    p1_gaps_count: int = Field(default=0, ge=0)


class CalculateCompositeScoreInput(BaseModel):
    """Strict input schema for `calculate_waf_composite_readiness_score`."""

    model_config = ConfigDict(extra="forbid")

    pillar_scores: list[PillarScoreEntry] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Scores and P0/P1 counts for evaluated GCP WAF pillars.",
    )
    require_all_six_pillars: bool = Field(
        default=True,
        description="Enforce that all 6 core GCP WAF pillars are present.",
    )


class CompositeReadinessScoreOutput(BaseModel):
    """Strict output schema for `calculate_waf_composite_readiness_score`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    weighted_raw_score: float = Field(..., ge=0.0, le=100.0)
    critical_gap_penalty: float = Field(..., ge=0.0, le=50.0)
    final_composite_score: float = Field(..., ge=0.0, le=100.0)
    readiness_tier: ReadinessTier
    total_p0_gaps: int = Field(..., ge=0)
    total_p1_gaps: int = Field(..., ge=0)
    pillar_breakdown: dict[str, int]
    missing_pillars: list[str] = Field(default_factory=list)


# ============================================================================
# 5. Historical Vector Search Schemas
# ============================================================================


class SearchHistoricalAssessmentsInput(BaseModel):
    """Strict input schema for `search_historical_architecture_assessments`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Semantic/keyword search query (e.g., 'Cloud SQL single zone' or 'NovaPay').",
    )
    pillar_filter: WafPillar | None = Field(
        default=None,
        description="Optional filter restricting results to one GCP WAF pillar.",
    )
    top_k: int = Field(default=5, ge=1, le=20)


class HistoricalAssessmentHit(BaseModel):
    """Single historical architecture assessment match."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    document_id: str
    document_title: str
    pillar: str
    pillar_score: int
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    summary: str
    top_gaps: list[str]
    assessed_at: str


class HistoricalSearchOutput(BaseModel):
    """Strict output schema for `search_historical_architecture_assessments`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "no_relevant_match"]
    query: str
    matches_count: int = Field(..., ge=0)
    matches: list[HistoricalAssessmentHit] = Field(default_factory=list)
    guidance: str = Field(
        default="",
        description="Guidance for the LLM when no historical match exceeds the relevance floor.",
    )


# ============================================================================
# 6. Cross-Pillar Synthesis & HITL Publication Schemas
# ============================================================================


class CrossPillarTradeOff(BaseModel):
    """Explicit architectural trade-off between two or more GCP WAF dimensions."""

    model_config = ConfigDict(extra="forbid")

    pillars_involved: list[WafPillar] = Field(..., min_length=2)
    tension_description: str = Field(..., min_length=10)
    balanced_gcp_resolution: str = Field(..., min_length=10)


class PrioritizedRoadmapPhase(BaseModel):
    """Phased remediation plan grouping actionable GCP improvements."""

    model_config = ConfigDict(extra="forbid")

    phase_name: str = Field(
        ...,
        description="e.g. 'Phase 1: Immediate P0 Security & SPOF Remediation (Days 1-14)'",
    )
    priority: GapSeverity
    actions: list[str] = Field(..., min_length=1)
    expected_outcome: str


class CrossPillarSynthesisOutput(BaseModel):
    """Strict output schema for the Cross-Pillar Gap Synthesizer Agent."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=25)
    cross_pillar_tradeoffs: list[CrossPillarTradeOff] = Field(default_factory=list)
    prioritized_roadmap: list[PrioritizedRoadmapPhase] = Field(..., min_length=1)
    quick_wins: list[str] = Field(default_factory=list)


class PublishRemediationRoadmapInput(BaseModel):
    """Strict input schema for high-stakes HITL `publish_approved_remediation_roadmap`."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=4, max_length=120)
    document_title: str = Field(..., min_length=3, max_length=200)
    composite_score: float = Field(..., ge=0.0, le=100.0)
    readiness_tier: ReadinessTier
    approving_architect_role: str = Field(
        default="Lead Cloud Architect",
        min_length=3,
        max_length=100,
    )
    remediation_markdown: str = Field(
        ...,
        min_length=30,
        max_length=100_000,
        description="Complete remediation roadmap Markdown to publish as an official signed-off artifact.",
    )


class PublishRoadmapOutput(BaseModel):
    """Strict output schema for `publish_approved_remediation_roadmap`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["published", "awaiting_human_confirmation", "rejected"]
    artifact_filename: str = ""
    document_id: str
    readiness_tier: ReadinessTier
    confirmation_message: str


class RunComprehensiveWorkflowInput(BaseModel):
    """Strict input schema for `run_comprehensive_waf_assessment_workflow`."""

    model_config = ConfigDict(extra="forbid")

    document_text: str = Field(
        ...,
        min_length=40,
        max_length=250_000,
        description="Full technical architecture specification to evaluate across all 6 GCP WAF pillars.",
    )
    document_title: str = Field(
        default="Submitted Technical Architecture Document",
        min_length=3,
        max_length=200,
        description="Descriptive name of the workload or technical design document.",
    )
    target_environment: Literal["production", "staging", "development"] = Field(
        default="production",
        description="Deployment environment tier used to calibrate WAF expectations.",
    )


class ComprehensiveWorkflowReportSummary(BaseModel):
    """Strict output schema returned by `run_comprehensive_waf_assessment_workflow`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    document_id: str
    document_title: str
    composite_score: CompositeReadinessScoreOutput
    pillar_assessments: dict[str, PillarAssessmentOutput]
    synthesis: CrossPillarSynthesisOutput
    self_evaluation: dict[str, Any]
    formatted_markdown_report: str


# Exported explicit JSON Schema catalog for static inspection and runtime validation
TOOL_JSON_SCHEMAS: dict[str, dict[str, dict[str, Any]]] = {
    "ingest_technical_architecture_document": {
        "input_schema": IngestDocumentInput.model_json_schema(),
        "output_schema": ArchitectureInventoryOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "retrieve_waf_pillar_control_checklist": {
        "input_schema": RetrieveChecklistInput.model_json_schema(),
        "output_schema": ChecklistRetrievalOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "persist_dimension_gap_assessment": {
        "input_schema": PersistGapAssessmentInput.model_json_schema(),
        "output_schema": PersistGapAssessmentOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "calculate_waf_composite_readiness_score": {
        "input_schema": CalculateCompositeScoreInput.model_json_schema(),
        "output_schema": CompositeReadinessScoreOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "search_historical_architecture_assessments": {
        "input_schema": SearchHistoricalAssessmentsInput.model_json_schema(),
        "output_schema": HistoricalSearchOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "publish_approved_remediation_roadmap": {
        "input_schema": PublishRemediationRoadmapInput.model_json_schema(),
        "output_schema": PublishRoadmapOutput.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
    "run_comprehensive_waf_assessment_workflow": {
        "input_schema": RunComprehensiveWorkflowInput.model_json_schema(),
        "output_schema": ComprehensiveWorkflowReportSummary.model_json_schema(),
        "error_schema": ToolErrorResponse.model_json_schema(),
    },
}
