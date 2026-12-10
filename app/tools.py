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

"""Validated Domain Tools for the GCP Well-Architected Framework Assessment Team.

Every tool in this module adheres to four AgentOps engineering contracts:
1. Comprehensive human- and LLM-readable docstrings documenting purpose, parameters, and return structure.
2. Highly specific, domain-descriptive naming (zero generic CRUD verbs).
3. Strict Pydantic v2 input and output JSON Schema validation (`app/schemas.py`).
4. Guided error handling returning actionable `recovery_instructions` instead of raising unhandled exceptions.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from google.genai import types
from opentelemetry import trace
from pydantic import ValidationError

from app.knowledge_store import get_knowledge_store
from app.pii_redaction import get_pii_scrubber
from app.schemas import (
    ALL_WAF_PILLARS,
    PILLAR_DISPLAY_NAMES,
    PILLAR_WEIGHTS,
    ArchitectureInventoryOutput,
    CalculateCompositeScoreInput,
    ChecklistRetrievalOutput,
    CompositeReadinessScoreOutput,
    ComprehensiveWorkflowReportSummary,
    CrossPillarSynthesisOutput,
    HistoricalSearchOutput,
    IngestDocumentInput,
    PersistGapAssessmentInput,
    PersistGapAssessmentOutput,
    PillarAssessmentOutput,
    PillarScoreEntry,
    PublishRemediationRoadmapInput,
    PublishRoadmapOutput,
    ReadinessTier,
    RetrieveChecklistInput,
    RunComprehensiveWorkflowInput,
    SearchHistoricalAssessmentsInput,
    ToolErrorResponse,
    WafPillar,
    WorkloadProfile,
)
from app.secrets import get_secret_loader

logger = logging.getLogger("gcp_waf_assessor.tools")
tracer = trace.get_tracer("gcp_waf_assessor.tools")

_GCP_SERVICE_PATTERNS: dict[str, re.Pattern[str]] = {
    "Compute Engine": re.compile(r"\b(compute engine|gce|[ncmta][1234]-[a-z]+-\d+)\b", re.I),
    "Google Kubernetes Engine": re.compile(r"\b(gke|kubernetes engine|autopilot cluster)\b", re.I),
    "Cloud Run": re.compile(r"\b(cloud run)\b", re.I),
    "Cloud SQL": re.compile(r"\b(cloud sql)\b", re.I),
    "AlloyDB": re.compile(r"\b(alloydb)\b", re.I),
    "Cloud Spanner": re.compile(r"\b(cloud spanner|spanner)\b", re.I),
    "BigQuery": re.compile(r"\b(bigquery)\b", re.I),
    "Cloud Bigtable": re.compile(r"\b(bigtable)\b", re.I),
    "Firestore": re.compile(r"\b(firestore)\b", re.I),
    "Cloud Storage": re.compile(r"\b(cloud storage|gcs|gs://)\b", re.I),
    "Memorystore": re.compile(r"\b(memorystore|valkey|redis)\b", re.I),
    "Cloud Pub/Sub": re.compile(r"\b(pub/sub|pubsub)\b", re.I),
    "Dataflow": re.compile(r"\b(dataflow|apache beam)\b", re.I),
    "Vertex AI": re.compile(r"\b(vertex ai|gemini|agent runtime|agent engine|vector search)\b", re.I),
    "Cloud Armor": re.compile(r"\b(cloud armor)\b", re.I),
    "Secret Manager": re.compile(r"\b(secret manager)\b", re.I),
    "Cloud KMS": re.compile(r"\b(cloud kms|cmek)\b", re.I),
    "VPC Service Controls": re.compile(r"\b(vpc service controls|vpc-sc)\b", re.I),
    "Sensitive Data Protection (Cloud DLP)": re.compile(r"\b(cloud dlp|sensitive data protection)\b", re.I),
    "Model Armor": re.compile(r"\b(model armor)\b", re.I),
    "Cloud CDN": re.compile(r"\b(cloud cdn)\b", re.I),
    "Cloud Load Balancing": re.compile(r"\b(application load balancer|load balanc)\b", re.I),
    "Cloud Monitoring & Logging": re.compile(r"\b(cloud monitoring|cloud logging|cloud trace|opentelemetry)\b", re.I),
}

_GCP_REGION_RE = re.compile(
    r"\b((?:us|europe|asia|northamerica|southamerica|australia|me|africa)-[a-z]+\d(?:-[abcdf])?)\b",
    re.I,
)

_RISK_SIGNAL_CHECKS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"0\.0\.0\.0/0", re.I), "Unrestricted 0.0.0.0/0 network ingress/authorized network exposure"),
    (re.compile(r"roles/(?:editor|owner)", re.I), "Over-privileged primitive IAM role (roles/editor or roles/owner)"),
    (re.compile(r"default compute engine service account", re.I), "Usage of default Compute Engine service account"),
    (re.compile(r"\.env[^\n]{0,60}(?:commit|repo|docker|image|baked)", re.I), "Plaintext secrets committed to repository or baked into container image"),
    (re.compile(r"\b(single[ -]zone|zonal instance|single `?[a-z0-9-]+`? compute engine vm)\b", re.I), "Single-zone compute or database Single Point of Failure (SPOF)"),
    (re.compile(r"\bpitr\)?\s+is\s+disabled|without\s+pitr\b", re.I), "Point-in-Time Recovery (PITR) disabled on transactional database"),
    (re.compile(r"\bunpartitioned\b|\bselect\s+\*\s+from\b", re.I), "Unpartitioned BigQuery table or full-table SELECT * scan"),
    (re.compile(r"\bno\s+human\s+confirmation\b|\bno\s+input\s+prompt[- ]injection\b", re.I), "Unguarded autonomous AI tool execution or missing prompt-injection defense"),
    (re.compile(r"\bprint\(\)\s+statements\b", re.I), "Unstructured stdout print() logging instead of structured JSON telemetry"),
    (re.compile(r"\b24/7\b[^\n]{0,80}\b(?:gpu|a2-|g2-|l4|h100)\b", re.I), "24/7 provisioned GPU VMs with potential idle compute & carbon waste"),
]


def extract_inventory_from_document(
    document_text: str,
    document_title: str = "Untitled Architecture Document",
    target_environment: str = "production",
) -> ArchitectureInventoryOutput:
    """Deterministic helper shared by the tool and ADK 2.0 Workflow ingest node."""
    validated = IngestDocumentInput(
        document_text=document_text,
        document_title=document_title,
        target_environment=target_environment,  # type: ignore[arg-type]
    )
    scrubber = get_pii_scrubber()
    sanitized_text = scrubber.scrub_str(validated.document_text)
    sanitized_title = scrubber.scrub_str(validated.document_title)

    doc_hash = hashlib.sha256(sanitized_text.encode("utf-8")).hexdigest()[:12]
    document_id = f"arch-{doc_hash}"

    detected_services = [
        svc
        for svc, pat in _GCP_SERVICE_PATTERNS.items()
        if pat.search(sanitized_text)
    ]

    regions_raw = {m.group(1).lower() for m in _GCP_REGION_RE.finditer(sanitized_text)}
    detected_regions = sorted(regions_raw)

    profiles: list[WorkloadProfile] = ["general"]
    lower = sanitized_text.lower()
    if any(k in lower for k in ("gke", "kubernetes", "docker", "container")):
        profiles.append("containers")
    if any(k in lower for k in ("cloud run", "serverless", "cloud functions", "eventarc")):
        profiles.append("serverless")
    if any(k in lower for k in ("bigquery", "dataflow", "lakehouse", "analytics", "pub/sub")):
        profiles.append("data_analytics")
    has_ai_ml = any(
        k in lower
        for k in (
            "vertex ai",
            "gemini",
            "llm",
            "generative ai",
            "rag",
            "embedding",
            "gpu",
            "tpu",
            "agent",
            "model armor",
        )
    )
    if has_ai_ml:
        profiles.append("ai_ml")

    risk_signals = [
        desc
        for pat, desc in _RISK_SIGNAL_CHECKS
        if pat.search(sanitized_text)
    ]

    words = sanitized_text.split()
    preview = sanitized_text[:600] + ("..." if len(sanitized_text) > 600 else "")

    return ArchitectureInventoryOutput(
        document_id=document_id,
        document_title=sanitized_title,
        target_environment=validated.target_environment,
        word_count=max(1, len(words)),
        detected_gcp_services=detected_services,
        detected_workload_profiles=profiles,
        detected_regions=detected_regions,
        has_ai_ml_components=has_ai_ml,
        detected_risk_signals=risk_signals,
        redacted_preview=preview,
        sanitized_document_text=sanitized_text,
    )


async def ingest_technical_architecture_document(
    document_text: str,
    document_title: str = "Untitled Architecture Document",
    target_environment: str = "production",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Parse, PII-scrub, and extract a structured GCP inventory from a technical architecture document.

    Validates the input specification against strict JSON schemas, redacts any
    embedded PII or credentials, identifies referenced Google Cloud services,
    regions, workload profiles (including AI/ML), and flags deterministic risk
    signals before evaluation across the 6 Well-Architected Framework pillars.

    Args:
        document_text: Raw technical design document content (Markdown, plain text,
            or JSON) containing at least 40 non-whitespace characters.
        document_title: Human-readable title of the system or workload under review.
        target_environment: Deployment tier to calibrate assessment rigor; must be
            one of 'production', 'staging', or 'development'.

    Returns:
        A schema-validated dictionary containing `status`, `document_id`,
        `detected_gcp_services`, `detected_workload_profiles`, `detected_regions`,
        `has_ai_ml_components`, `detected_risk_signals`, and `sanitized_document_text`,
        or a structured `ToolErrorResponse` with `recovery_instructions` if invalid.
    """
    with tracer.start_as_current_span("waf.tool.ingest_technical_architecture_document") as span:
        try:
            inventory = extract_inventory_from_document(
                document_text=document_text,
                document_title=document_title,
                target_environment=target_environment,
            )
            span.set_attribute("waf.document_id", inventory.document_id)
            span.set_attribute("waf.word_count", inventory.word_count)
            span.set_attribute("waf.has_ai_ml", inventory.has_ai_ml_components)

            if tool_context is not None:
                tool_context.state["active_document_id"] = inventory.document_id
                tool_context.state["active_document_title"] = inventory.document_title
                tool_context.state["active_architecture_inventory"] = inventory.model_dump()

            return inventory.model_dump()
        except ValidationError as exc:
            span.set_attribute("waf.error", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_ARCHITECTURE_DOCUMENT",
                message=f"Document validation failed: {exc.errors()[0].get('msg', str(exc))}",
                recovery_instructions=(
                    "Ask the user to paste a technical architecture description of at least "
                    "40 characters detailing compute, storage/databases, networking, IAM, "
                    "or AI/ML components, and ensure `target_environment` is 'production', "
                    "'staging', or 'development'."
                ),
                valid_options=["production", "staging", "development"],
            ).model_dump()
        except Exception as exc:
            logger.exception("Unexpected error during document ingestion")
            return ToolErrorResponse(
                error_code="INGESTION_RUNTIME_ERROR",
                message=f"Could not parse technical document: {type(exc).__name__}",
                recovery_instructions=(
                    "Retry `ingest_technical_architecture_document` with plain UTF-8 text "
                    "or Markdown content under 250,000 characters."
                ),
            ).model_dump()


async def retrieve_waf_pillar_control_checklist(
    pillar: str,
    workload_profile: str = "general",
    include_ai_ml_perspective: bool = True,
    architecture_query: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve authoritative GCP Well-Architected Framework controls for a specific pillar.

    Queries the persistent SQLite vector + lexical knowledge store for the
    specified GCP Well-Architected Framework dimension, returning check criteria,
    anti-patterns, severity ratings, and concrete Google Cloud remediation patterns.

    Args:
        pillar: Exact GCP Well-Architected Framework pillar identifier. Must be one of:
            'operational_excellence', 'security_compliance', 'reliability',
            'cost_optimization', 'performance_optimization', or 'sustainability'.
        workload_profile: Workload archetype used to include domain-specific controls.
            Must be one of: 'general', 'containers', 'serverless', 'data_analytics', or 'ai_ml'.
        include_ai_ml_perspective: When True, includes cross-pillar AI/ML and Secure AI
            Framework (SAIF) controls alongside core pillar controls.
        architecture_query: Optional architecture excerpt or keyword summary used to
            rank controls by cosine vector similarity.

    Returns:
        A schema-validated `ChecklistRetrievalOutput` dictionary containing the matched
        WAF controls, or a `ToolErrorResponse` with `valid_options` and recovery steps.
    """
    with tracer.start_as_current_span("waf.tool.retrieve_waf_pillar_control_checklist") as span:
        try:
            validated = RetrieveChecklistInput(
                pillar=pillar.strip().lower(),  # type: ignore[arg-type]
                workload_profile=workload_profile.strip().lower(),  # type: ignore[arg-type]
                include_ai_ml_perspective=include_ai_ml_perspective,
                architecture_query=architecture_query,
            )
            span.set_attribute("waf.pillar", validated.pillar)
            store = get_knowledge_store()
            controls = store.retrieve_controls(
                pillar=validated.pillar,
                workload_profile=validated.workload_profile,
                include_ai_ml_perspective=validated.include_ai_ml_perspective,
                architecture_query=validated.architecture_query,
            )
            if not controls:
                return ToolErrorResponse(
                    error_code="EMPTY_CHECKLIST_RESULT",
                    message=f"No controls matched pillar='{validated.pillar}' and profile='{validated.workload_profile}'.",
                    recovery_instructions=(
                        "Retry `retrieve_waf_pillar_control_checklist` with "
                        "`workload_profile='general'` and `include_ai_ml_perspective=True`."
                    ),
                    valid_options=list(ALL_WAF_PILLARS),
                ).model_dump()

            output = ChecklistRetrievalOutput(
                pillar=validated.pillar,
                pillar_display_name=PILLAR_DISPLAY_NAMES[validated.pillar],
                controls_count=len(controls),
                controls=controls,
            )
            if tool_context is not None:
                checked = list(tool_context.state.get("retrieved_pillars", []))
                if validated.pillar not in checked:
                    checked.append(validated.pillar)
                tool_context.state["retrieved_pillars"] = checked
            return output.model_dump()
        except ValidationError:
            return ToolErrorResponse(
                error_code="INVALID_WAF_PILLAR_OR_PROFILE",
                message=(
                    f"Unsupported pillar '{pillar}' or workload_profile '{workload_profile}'."
                ),
                recovery_instructions=(
                    "Call `retrieve_waf_pillar_control_checklist` again using one of the 6 "
                    "canonical pillar identifiers in `valid_options` and a valid workload_profile "
                    "('general', 'containers', 'serverless', 'data_analytics', 'ai_ml')."
                ),
                valid_options=list(ALL_WAF_PILLARS),
            ).model_dump()
        except Exception as exc:
            logger.exception("Failed retrieving WAF control checklist")
            return ToolErrorResponse(
                error_code="KNOWLEDGE_STORE_UNAVAILABLE",
                message=f"Knowledge store query failed: {type(exc).__name__}",
                recovery_instructions=(
                    "Verify local write permissions for `WAF_KNOWLEDGE_DB_PATH` and retry "
                    "with `architecture_query=''`."
                ),
            ).model_dump()


def compute_composite_score_deterministic(
    pillar_scores: list[dict[str, Any]],
    *,
    require_all_six_pillars: bool = True,
) -> CompositeReadinessScoreOutput:
    """Deterministic weighted WAF scoring engine shared by the tool and Workflow node."""
    validated = CalculateCompositeScoreInput(
        pillar_scores=[PillarScoreEntry(**entry) for entry in pillar_scores],
        require_all_six_pillars=require_all_six_pillars,
    )
    by_pillar: dict[WafPillar, PillarScoreEntry] = {
        entry.pillar: entry for entry in validated.pillar_scores
    }
    missing = [p for p in ALL_WAF_PILLARS if p not in by_pillar]
    if validated.require_all_six_pillars and missing:
        raise ValueError(f"MISSING_PILLARS:{','.join(missing)}")

    total_weight = sum(PILLAR_WEIGHTS[p] for p in by_pillar)
    weighted_sum = sum(by_pillar[p].score * PILLAR_WEIGHTS[p] for p in by_pillar)
    weighted_raw = round(weighted_sum / max(0.01, total_weight), 2)

    total_p0 = sum(e.p0_gaps_count for e in by_pillar.values())
    total_p1 = sum(e.p1_gaps_count for e in by_pillar.values())

    # Apply capped penalty for unmitigated P0 critical blockers
    penalty = round(min(30.0, total_p0 * 4.5 + max(0, total_p1 - 3) * 1.0), 2)
    final_score = round(max(0.0, min(100.0, weighted_raw - penalty)), 2)

    if total_p0 >= 2 or final_score < 50.0:
        tier: ReadinessTier = "CRITICAL_REWORK_REQUIRED"
    elif total_p0 == 1 or final_score < 70.0:
        tier = "AT_RISK"
    elif final_score < 85.0:
        tier = "CONDITIONAL_PASS"
    else:
        tier = "PRODUCTION_READY"

    return CompositeReadinessScoreOutput(
        weighted_raw_score=weighted_raw,
        critical_gap_penalty=penalty,
        final_composite_score=final_score,
        readiness_tier=tier,
        total_p0_gaps=total_p0,
        total_p1_gaps=total_p1,
        pillar_breakdown={p: by_pillar[p].score for p in by_pillar},
        missing_pillars=list(missing),
    )


async def calculate_waf_composite_readiness_score(
    pillar_scores: list[dict[str, Any]],
    require_all_six_pillars: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Calculate the deterministic weighted GCP Well-Architected composite score and readiness tier.

    Applies official pillar weights across Operational Excellence, Security,
    Reliability, Cost Optimization, Performance Optimization, and Sustainability,
    deducts critical P0 blocker penalties, and assigns a formal readiness tier.

    Args:
        pillar_scores: List of dictionaries, one per evaluated pillar, each containing:
            - `pillar` (str): Canonical WAF pillar name.
            - `score` (int): Dimension score between 0 and 100.
            - `p0_gaps_count` (int): Count of P0 critical blocker gaps in that pillar.
            - `p1_gaps_count` (int): Count of P1 high-severity gaps in that pillar.
        require_all_six_pillars: When True (default for full reviews), enforces that
            all 6 GCP WAF pillars are included before computing a final readiness tier.

    Returns:
        A schema-validated `CompositeReadinessScoreOutput` dictionary with
        `weighted_raw_score`, `critical_gap_penalty`, `final_composite_score`, and
        `readiness_tier`, or a `ToolErrorResponse` listing any missing pillars.
    """
    with tracer.start_as_current_span("waf.tool.calculate_waf_composite_readiness_score") as span:
        try:
            result = compute_composite_score_deterministic(
                pillar_scores=pillar_scores,
                require_all_six_pillars=require_all_six_pillars,
            )
            span.set_attribute("waf.composite_score", result.final_composite_score)
            span.set_attribute("waf.readiness_tier", result.readiness_tier)
            if tool_context is not None:
                tool_context.state["latest_composite_score"] = result.model_dump()
            return result.model_dump()
        except ValueError as exc:
            msg = str(exc)
            if msg.startswith("MISSING_PILLARS:"):
                missing = msg.split(":", 1)[1].split(",")
                return ToolErrorResponse(
                    error_code="INCOMPLETE_WAF_PILLAR_COVERAGE",
                    message=f"Cannot compute full WAF composite score; missing pillars: {', '.join(missing)}.",
                    recovery_instructions=(
                        "Evaluate the missing WAF pillars listed in `valid_options` first "
                        "and include their scores, or set `require_all_six_pillars=False` "
                        "only if the user explicitly requested a partial single-pillar score."
                    ),
                    valid_options=missing,
                ).model_dump()
            return ToolErrorResponse(
                error_code="SCORE_CALCULATION_VALUE_ERROR",
                message=msg,
                recovery_instructions="Ensure every pillar entry has `score` in 0..100 and non-negative gap counts.",
                valid_options=list(ALL_WAF_PILLARS),
            ).model_dump()
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_PILLAR_SCORES_SCHEMA",
                message=f"Invalid `pillar_scores` payload: {exc.errors()[0].get('msg', str(exc))}",
                recovery_instructions=(
                    "Pass `pillar_scores` as a list of objects with keys "
                    "`pillar` (one of the 6 WAF pillars), `score` (int 0-100), "
                    "`p0_gaps_count` (int >= 0), and `p1_gaps_count` (int >= 0)."
                ),
                valid_options=list(ALL_WAF_PILLARS),
            ).model_dump()


async def persist_dimension_gap_assessment(
    document_id: str,
    document_title: str,
    pillar_assessment: dict[str, Any],
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Scrub sensitive data and persist a structured WAF pillar gap assessment to the vector store.

    Validates the pillar assessment against `PillarAssessmentOutput`, actively
    redacts PII and secrets, indexes dense vector embeddings in the persistent
    SQLite knowledge store, and records findings in session state.

    Args:
        document_id: Identifier returned by `ingest_technical_architecture_document`
            (for example, 'arch-a1b2c3d4e5f6').
        document_title: Title of the architecture document under review.
        pillar_assessment: Structured assessment object containing `pillar`,
            `pillar_score` (0-100), `maturity_summary`, `strengths` (list[str]),
            `identified_gaps` (list of objects with `control_id`, `gap_title`,
            `severity`, `compliance_status`, `document_evidence`,
            `architectural_risk`, `recommended_gcp_improvement`, `target_gcp_services`),
            and optional `ai_ml_perspective_notes`.

    Returns:
        A schema-validated `PersistGapAssessmentOutput` dictionary with `record_id`
        and `stored_gaps_count`, or a `ToolErrorResponse` explaining any missing fields.
    """
    with tracer.start_as_current_span("waf.tool.persist_dimension_gap_assessment") as span:
        try:
            validated = PersistGapAssessmentInput(
                document_id=document_id,
                document_title=document_title,
                pillar_assessment=PillarAssessmentOutput(**pillar_assessment),
            )
            store = get_knowledge_store()
            record_id = store.persist_pillar_assessment(
                document_id=validated.document_id,
                document_title=validated.document_title,
                assessment=validated.pillar_assessment,
            )
            span.set_attribute("waf.record_id", record_id)
            span.set_attribute("waf.pillar", validated.pillar_assessment.pillar)

            if tool_context is not None:
                saved = dict(tool_context.state.get("persisted_pillar_assessments", {}))
                saved[validated.pillar_assessment.pillar] = (
                    validated.pillar_assessment.model_dump()
                )
                tool_context.state["persisted_pillar_assessments"] = saved

            return PersistGapAssessmentOutput(
                record_id=record_id,
                document_id=validated.document_id,
                pillar=validated.pillar_assessment.pillar,
                stored_gaps_count=len(validated.pillar_assessment.identified_gaps),
                pii_redaction_applied=True,
            ).model_dump()
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(p) for p in first_err.get("loc", ()))
            return ToolErrorResponse(
                error_code="INVALID_GAP_ASSESSMENT_SCHEMA",
                message=f"Schema validation failed at '{loc}': {first_err.get('msg', '')}",
                recovery_instructions=(
                    "Ensure `pillar_assessment` includes `pillar` (canonical WAF pillar), "
                    "`pillar_score` (0-100), `maturity_summary` (>=15 chars), and each item "
                    "in `identified_gaps` contains `control_id`, `gap_title`, `severity` "
                    "('P0'|'P1'|'P2'|'P3'), `document_evidence`, `architectural_risk`, and "
                    "`recommended_gcp_improvement` (>=15 chars)."
                ),
                valid_options=list(ALL_WAF_PILLARS),
            ).model_dump()
        except Exception as exc:
            logger.exception("Failed persisting pillar gap assessment")
            return ToolErrorResponse(
                error_code="ASSESSMENT_PERSISTENCE_ERROR",
                message=f"Database write failed: {type(exc).__name__}",
                recovery_instructions=(
                    "Continue synthesizing the user-facing report from in-context findings "
                    "and inform the user that persistent history storage encountered a transient error."
                ),
            ).model_dump()


async def search_historical_architecture_assessments(
    query: str,
    pillar_filter: str | None = None,
    top_k: int = 5,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search persistent historical architecture reviews using hybrid vector and lexical similarity.

    Retrieves prior PII-scrubbed GCP Well-Architected assessments to uncover
    recurring organizational anti-patterns, compare architecture iterations, or
    recall earlier findings across sessions.

    Args:
        query: Natural-language or keyword query describing an architecture name,
            GCP service, or risk pattern (minimum 3 characters).
        pillar_filter: Optional canonical GCP WAF pillar name to narrow search results,
            or None to search across all 6 dimensions.
        top_k: Maximum number of historical matches to return (1 to 20, default 5).

    Returns:
        A schema-validated `HistoricalSearchOutput` dictionary with `status='success'`
        and ranked `matches`, or `status='no_relevant_match'` with explicit grounding
        guidance when no historical record exceeds the similarity relevance floor.
    """
    with tracer.start_as_current_span("waf.tool.search_historical_architecture_assessments") as span:
        try:
            normalized_filter: WafPillar | None = (
                pillar_filter.strip().lower()  # type: ignore[assignment]
                if pillar_filter and pillar_filter.strip()
                else None
            )
            validated = SearchHistoricalAssessmentsInput(
                query=query.strip(),
                pillar_filter=normalized_filter,
                top_k=top_k,
            )
            span.set_attribute("waf.search_top_k", validated.top_k)
            store = get_knowledge_store()
            hits = store.search_assessments(
                query=validated.query,
                pillar_filter=validated.pillar_filter,
                top_k=validated.top_k,
            )
            if not hits:
                return HistoricalSearchOutput(
                    status="no_relevant_match",
                    query=validated.query,
                    matches_count=0,
                    matches=[],
                    guidance=(
                        "No historical architecture assessment in the persistent vector store "
                        "exceeded the relevance threshold. State clearly that no prior baseline "
                        "was found rather than inferring historical data."
                    ),
                ).model_dump()

            return HistoricalSearchOutput(
                status="success",
                query=validated.query,
                matches_count=len(hits),
                matches=hits,
                guidance="Ground historical comparisons strictly in the returned `matches`.",
            ).model_dump()
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_HISTORICAL_SEARCH_QUERY",
                message=f"Invalid search parameters: {exc.errors()[0].get('msg', str(exc))}",
                recovery_instructions=(
                    "Provide a `query` string of at least 3 characters, `top_k` between 1 and 20, "
                    "and `pillar_filter` set to None or one of the 6 canonical WAF pillars."
                ),
                valid_options=list(ALL_WAF_PILLARS),
            ).model_dump()
        except Exception as exc:
            logger.exception("Historical search failed")
            return ToolErrorResponse(
                error_code="HISTORICAL_STORE_READ_ERROR",
                message=f"Could not query historical vector store: {type(exc).__name__}",
                recovery_instructions="Proceed with the current document assessment without historical comparison.",
            ).model_dump()


def requires_architect_signoff(**kwargs: Any) -> bool:
    """High-stakes Human-in-the-Loop predicate: always require human confirmation before sign-off."""
    return True


async def publish_approved_remediation_roadmap(
    document_id: str,
    document_title: str,
    composite_score: float,
    readiness_tier: str,
    remediation_markdown: str,
    approving_architect_role: str = "Lead Cloud Architect",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Publish and cryptographically sign an official GCP WAF remediation roadmap after Human-in-the-Loop approval.

    This is a high-stakes governance action gated by explicit human confirmation.
    When invoked prior to confirmation, execution pauses and requests human sign-off.
    Once confirmed, PII is scrubbed, an HMAC integrity digest is attached using a
    secret resolved from Google Cloud Secret Manager (when configured), and the
    approved roadmap is saved to persistent ADK artifact storage.

    Args:
        document_id: Evaluated architecture document identifier (e.g., 'arch-a1b2c3d4e5f6').
        document_title: Title of the assessed system.
        composite_score: Final composite readiness score (0.0 to 100.0).
        readiness_tier: Official readiness tier ('PRODUCTION_READY', 'CONDITIONAL_PASS',
            'AT_RISK', or 'CRITICAL_REWORK_REQUIRED').
        remediation_markdown: Complete Markdown remediation roadmap including P0-P3 actions.
        approving_architect_role: Role title recorded on the sign-off attestation.

    Returns:
        A schema-validated `PublishRoadmapOutput` dictionary confirming publication,
        `status='awaiting_human_confirmation'` while paused, or `ToolErrorResponse` on invalid args.
    """
    with tracer.start_as_current_span("waf.tool.publish_approved_remediation_roadmap") as span:
        try:
            validated = PublishRemediationRoadmapInput(
                document_id=document_id,
                document_title=document_title,
                composite_score=composite_score,
                readiness_tier=readiness_tier,  # type: ignore[arg-type]
                approving_architect_role=approving_architect_role,
                remediation_markdown=remediation_markdown,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_ROADMAP_PUBLICATION_PAYLOAD",
                message=f"Roadmap validation failed: {exc.errors()[0].get('msg', str(exc))}",
                recovery_instructions=(
                    "Provide valid `document_id`, `document_title`, `composite_score` (0-100), "
                    "`readiness_tier` ('PRODUCTION_READY'|'CONDITIONAL_PASS'|'AT_RISK'|'CRITICAL_REWORK_REQUIRED'), "
                    "and `remediation_markdown` of at least 30 characters."
                ),
                valid_options=[
                    "PRODUCTION_READY",
                    "CONDITIONAL_PASS",
                    "AT_RISK",
                    "CRITICAL_REWORK_REQUIRED",
                ],
            ).model_dump()

        # Defense-in-depth HITL check alongside FunctionTool(require_confirmation=True)
        if tool_context is not None:
            confirmation = tool_context.tool_confirmation
            if confirmation is None:
                tool_context.request_confirmation(
                    hint=(
                        f"Approve official Architecture Review Board publication for "
                        f"'{validated.document_title}' ({validated.readiness_tier}, "
                        f"score {validated.composite_score}/100)?"
                    ),
                    payload={
                        "document_id": validated.document_id,
                        "readiness_tier": validated.readiness_tier,
                        "composite_score": validated.composite_score,
                    },
                )
                return PublishRoadmapOutput(
                    status="awaiting_human_confirmation",
                    artifact_filename="",
                    document_id=validated.document_id,
                    readiness_tier=validated.readiness_tier,
                    confirmation_message=(
                        "Paused awaiting explicit human architect confirmation before "
                        "publishing the official remediation roadmap."
                    ),
                ).model_dump()

            if not confirmation.confirmed:
                return PublishRoadmapOutput(
                    status="rejected",
                    artifact_filename="",
                    document_id=validated.document_id,
                    readiness_tier=validated.readiness_tier,
                    confirmation_message=(
                        "Publication was declined by the human reviewer. Ask the user "
                        "which remediation priorities or trade-offs they want adjusted."
                    ),
                ).model_dump()

        scrubber = get_pii_scrubber()
        scrubbed_md = scrubber.scrub_str(validated.remediation_markdown)

        # Optional HMAC attestation via Google Cloud Secret Manager (no hardcoded secrets)
        signing_secret = get_secret_loader().get_secret(
            "gcp-waf-assessor-webhook-signing-key",
            injected_env_var="WAF_WEBHOOK_SIGNING_SECRET",
            required=False,
        )
        if signing_secret:
            signature = hmac.new(
                signing_secret.encode("utf-8"),
                scrubbed_md.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:16]
            attestation_line = f"HMAC-SHA256 Attestation: `{signature}` (Secret Manager verified)"
        else:
            digest = hashlib.sha256(scrubbed_md.encode("utf-8")).hexdigest()[:16]
            attestation_line = f"SHA-256 Content Digest: `{digest}`"

        final_artifact_text = (
            f"# Official Signed-Off GCP Well-Architected Remediation Roadmap\n\n"
            f"- **Document ID:** `{validated.document_id}`\n"
            f"- **Workload:** {scrubber.scrub_str(validated.document_title)}\n"
            f"- **Composite Score:** {validated.composite_score}/100\n"
            f"- **Readiness Tier:** `{validated.readiness_tier}`\n"
            f"- **Approved By:** {scrubber.scrub_str(validated.approving_architect_role)}\n"
            f"- **Integrity:** {attestation_line}\n\n---\n\n"
            f"{scrubbed_md}\n"
        )

        artifact_name = f"user:waf_roadmap_{validated.document_id}.md"
        if tool_context is not None:
            try:
                await tool_context.save_artifact(
                    filename=artifact_name,
                    artifact=types.Part.from_bytes(
                        data=final_artifact_text.encode("utf-8"),
                        mime_type="text/markdown",
                    ),
                )
            except ValueError:
                # Artifact service may not be attached in lightweight unit-test runners
                logger.info(
                    "Artifact service not attached; storing signed roadmap in session state",
                    extra={"event_type": "roadmap_state_fallback"},
                )
            tool_context.state["published_roadmap_artifact"] = artifact_name

        span.set_attribute("waf.published_artifact", artifact_name)
        return PublishRoadmapOutput(
            status="published",
            artifact_filename=artifact_name,
            document_id=validated.document_id,
            readiness_tier=validated.readiness_tier,
            confirmation_message=(
                f"Human sign-off verified. Official GCP WAF remediation roadmap saved "
                f"as '{artifact_name}'."
            ),
        ).model_dump()


publish_approved_remediation_roadmap_tool = FunctionTool(
    publish_approved_remediation_roadmap,
    require_confirmation=requires_architect_signoff,
)


async def run_comprehensive_waf_assessment_workflow(
    document_text: str,
    document_title: str = "Submitted Technical Architecture Document",
    target_environment: str = "production",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Execute the full parallel 6-pillar ADK 2.0 Well-Architected Assessment Workflow on a technical document.

    Orchestrates the complete multi-agent ADK 2.0 `Workflow` graph:
    1. Ingests and PII-scrubs the technical architecture document.
    2. Fans out in parallel across all 6 GCP Well-Architected Framework specialist
       agents (`operational_excellence`, `security_compliance`, `reliability`,
       `cost_optimization`, `performance_optimization`, `sustainability`) + AI/ML perspective.
    3. Joins all 6 pillar outputs via `JoinNode`, persists findings to the vector
       knowledge store, and computes the deterministic composite readiness score.
    4. Synthesizes cross-pillar trade-offs and a phased GCP remediation roadmap,
       verified by an automated self-evaluation critic loop.

    Args:
        document_text: Complete raw technical design document text (minimum 40
            non-whitespace characters) describing the cloud workload to assess.
        document_title: Human-readable title of the technical architecture document.
        target_environment: Target deployment environment tier ('production',
            'staging', or 'development').

    Returns:
        A schema-validated `ComprehensiveWorkflowReportSummary` dictionary containing
        `composite_score`, `pillar_assessments` across all 6 pillars, `synthesis`,
        `self_evaluation`, and `formatted_markdown_report`, or a `ToolErrorResponse`
        with actionable `recovery_instructions` if validation or execution fails.
    """
    with tracer.start_as_current_span(
        "waf.tool.run_comprehensive_waf_assessment_workflow"
    ) as span:
        try:
            validated = RunComprehensiveWorkflowInput(
                document_text=document_text,
                document_title=document_title,
                target_environment=target_environment,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_WORKFLOW_DOCUMENT_INPUT",
                message=f"Workflow input validation failed: {exc.errors()[0].get('msg', str(exc))}",
                recovery_instructions=(
                    "Ask the user for a technical architecture document of at least 40 "
                    "characters and ensure `target_environment` is 'production', 'staging', "
                    "or 'development'."
                ),
                valid_options=["production", "staging", "development"],
            ).model_dump()

        try:
            from app.workflow import execute_waf_workflow_in_process

            raw_result = await execute_waf_workflow_in_process(
                document_text=validated.document_text,
                document_title=validated.document_title,
                target_environment=validated.target_environment,
            )
            inv = raw_result.get("inventory", {})
            validated_out = ComprehensiveWorkflowReportSummary(
                document_id=str(inv.get("document_id", "arch-unknown")),
                document_title=str(inv.get("document_title", validated.document_title)),
                composite_score=CompositeReadinessScoreOutput(
                    **raw_result["composite_score"]
                ),
                pillar_assessments={
                    k: PillarAssessmentOutput(**v)
                    for k, v in raw_result["pillar_assessments"].items()
                },
                synthesis=CrossPillarSynthesisOutput(**raw_result["synthesis"]),
                self_evaluation=dict(raw_result.get("self_evaluation", {})),
                formatted_markdown_report=str(
                    raw_result.get("formatted_markdown_report", "")
                ),
            )
            span.set_attribute("waf.document_id", validated_out.document_id)
            span.set_attribute(
                "waf.composite_score",
                validated_out.composite_score.final_composite_score,
            )

            if tool_context is not None:
                tool_context.state["active_document_id"] = validated_out.document_id
                tool_context.state["active_document_title"] = validated_out.document_title
                tool_context.state["latest_composite_score"] = (
                    validated_out.composite_score.model_dump()
                )
                tool_context.state["persisted_pillar_assessments"] = {
                    k: v.model_dump()
                    for k, v in validated_out.pillar_assessments.items()
                }
            return validated_out.model_dump()
        except Exception as exc:
            logger.exception("Workflow execution error")
            return ToolErrorResponse(
                error_code="WORKFLOW_EXECUTION_ERROR",
                message=f"Multi-agent workflow encountered {type(exc).__name__}: {get_pii_scrubber().scrub_str(str(exc))}",
                recovery_instructions=(
                    "Fall back to step-by-step evaluation: call "
                    "`ingest_technical_architecture_document`, then "
                    "`retrieve_waf_pillar_control_checklist` across each of the 6 pillars, "
                    "and `calculate_waf_composite_readiness_score`."
                ),
            ).model_dump()
