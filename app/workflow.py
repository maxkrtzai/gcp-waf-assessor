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

"""ADK 2.0 Graph Workflow Orchestrating the 6-Pillar GCP WAF Assessment Team.

Graph Topology (`google.adk.workflow.Workflow`):
    START
      └──► prepare_waf_assessment_bundle (FunctionNode: ingest + PII scrub + vector checklist retrieval)
             ├──► wf_operational_excellence   (LlmAgent: Flash)
             ├──► wf_security_compliance      (LlmAgent: Pro + FallbackModel)
             ├──► wf_reliability              (LlmAgent: Flash)
             ├──► wf_cost_optimization        (LlmAgent: Flash)
             ├──► wf_performance_optimization (LlmAgent: Flash)
             └──► wf_sustainability           (LlmAgent: Flash)
                    └──► JoinNode("merge_all_six_pillars")
                           └──► score_and_persist_pillars (FunctionNode: deterministic score + SQLite vector store)
                                  └──► cross_pillar_gap_synthesizer (LlmAgent: Pro + FallbackModel)
                                         └──► self_evaluation_quality_gate (FunctionNode: Self-Eval Critic)
                                                ├── route="revise" (max 2) ──► cross_pillar_gap_synthesizer
                                                ├── route="human_gate"     ──► human_signoff_workflow_gate ──► format_final_waf_report
                                                └── route="approved"       ──► format_final_waf_report
"""

from __future__ import annotations

import json
import logging
from typing import Any

from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.runners import InMemoryRunner
from google.adk.workflow import FunctionNode, JoinNode, RetryConfig, START, Workflow
from google.genai import types
from opentelemetry import trace

from app.guardrails import WafSecurityAndPolicyPlugin, evaluate_synthesis_quality
from app.knowledge_store import get_knowledge_store
from app.observability import ObservabilityAndAuditPlugin
from app.schemas import (
    ALL_WAF_PILLARS,
    PILLAR_DISPLAY_NAMES,
    CrossPillarSynthesisOutput,
    PillarAssessmentOutput,
    WafPillar,
)
from app.specialists import (
    create_cross_pillar_synthesizer_node,
    create_workflow_pillar_node,
)
from app.tools import (
    compute_composite_score_deterministic,
    extract_inventory_from_document,
)

logger = logging.getLogger("gcp_waf_assessor.workflow")
tracer = trace.get_tracer("gcp_waf_assessor.workflow")

MAX_CRITIC_REVISIONS = 2

_NODE_TO_PILLAR: dict[str, WafPillar] = {
    f"wf_{p}": p for p in ALL_WAF_PILLARS
}


def _extract_raw_request_payload(node_input: Any) -> dict[str, Any]:
    """Unpack either a `types.Content` message or structured dict from `START`."""
    raw_text = ""
    if isinstance(node_input, types.Content):
        raw_text = "\n".join(
            p.text for p in (node_input.parts or []) if p.text
        ).strip()
    elif isinstance(node_input, dict):
        return node_input
    else:
        raw_text = str(node_input or "").strip()

    if raw_text.startswith("{") and raw_text.endswith("}"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "document_text" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

    return {
        "document_text": raw_text,
        "document_title": "Submitted Technical Architecture Document",
        "target_environment": "production",
        "require_human_signoff": False,
    }


def prepare_waf_assessment_bundle(ctx: Context, node_input: Any) -> Event:
    """Ingest technical document, scrub PII, and retrieve vector-ranked WAF controls for all 6 pillars."""
    with tracer.start_as_current_span("waf.workflow.prepare_bundle") as span:
        payload = _extract_raw_request_payload(node_input)
        inventory = extract_inventory_from_document(
            document_text=str(payload.get("document_text", "")),
            document_title=str(
                payload.get("document_title", "Submitted Technical Architecture Document")
            ),
            target_environment=str(payload.get("target_environment", "production")),
        )
        require_signoff = bool(payload.get("require_human_signoff", False))
        span.set_attribute("waf.document_id", inventory.document_id)

        store = get_knowledge_store()
        primary_profile = (
            "ai_ml"
            if inventory.has_ai_ml_components
            else (
                inventory.detected_workload_profiles[-1]
                if inventory.detected_workload_profiles
                else "general"
            )
        )

        checklists_by_pillar: dict[str, list[dict[str, Any]]] = {}
        for pillar in ALL_WAF_PILLARS:
            controls = store.retrieve_controls(
                pillar=pillar,
                workload_profile=primary_profile,
                include_ai_ml_perspective=inventory.has_ai_ml_components,
                architecture_query=inventory.redacted_preview,
            )
            checklists_by_pillar[pillar] = [
                {
                    "control_id": c.control_id,
                    "title": c.title,
                    "severity_if_missing": c.severity_if_missing,
                    "check_criteria": c.check_criteria,
                    "gcp_recommendations": c.gcp_recommendations,
                }
                for c in controls
            ]

        enriched_prompt = json.dumps(
            {
                "document_id": inventory.document_id,
                "document_title": inventory.document_title,
                "target_environment": inventory.target_environment,
                "detected_gcp_services": inventory.detected_gcp_services,
                "detected_regions": inventory.detected_regions,
                "has_ai_ml_components": inventory.has_ai_ml_components,
                "detected_risk_signals": inventory.detected_risk_signals,
                "sanitized_architecture_document": inventory.sanitized_document_text,
                "waf_reference_controls_by_pillar": checklists_by_pillar,
            },
            indent=2,
        )

        return Event(
            output=enriched_prompt,
            state={
                "workflow_inventory": inventory.model_dump(),
                "revision_attempt": 0,
                "require_human_signoff": require_signoff,
            },
        )


def score_and_persist_pillars(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Validate 6 parallel pillar outputs, persist to SQLite vector DB, and compute composite score."""
    with tracer.start_as_current_span("waf.workflow.score_and_persist") as span:
        inventory_dict: dict[str, Any] = dict(ctx.state.get("workflow_inventory") or {})
        doc_id = str(inventory_dict.get("document_id", "arch-unknown"))
        doc_title = str(inventory_dict.get("document_title", "Architecture Document"))

        store = get_knowledge_store()
        validated_pillars: dict[str, dict[str, Any]] = {}
        score_entries: list[dict[str, Any]] = []

        for node_name, expected_pillar in _NODE_TO_PILLAR.items():
            raw_out = node_input.get(node_name) or {}
            if isinstance(raw_out, PillarAssessmentOutput):
                parsed = raw_out
            elif isinstance(raw_out, dict):
                # Enforce canonical pillar name even if LLM varied casing
                normalized = {**raw_out, "pillar": expected_pillar}
                parsed = PillarAssessmentOutput(**normalized)
            else:
                raise ValueError(
                    f"Specialist node '{node_name}' returned unexpected type {type(raw_out)}"
                )

            store.persist_pillar_assessment(
                document_id=doc_id,
                document_title=doc_title,
                assessment=parsed,
            )
            validated_pillars[expected_pillar] = parsed.model_dump()
            p0_cnt = sum(1 for g in parsed.identified_gaps if g.severity == "P0")
            p1_cnt = sum(1 for g in parsed.identified_gaps if g.severity == "P1")
            score_entries.append(
                {
                    "pillar": expected_pillar,
                    "score": parsed.pillar_score,
                    "p0_gaps_count": p0_cnt,
                    "p1_gaps_count": p1_cnt,
                }
            )

        composite = compute_composite_score_deterministic(
            score_entries, require_all_six_pillars=True
        )
        span.set_attribute("waf.composite_score", composite.final_composite_score)
        span.set_attribute("waf.readiness_tier", composite.readiness_tier)

        synthesis_input = json.dumps(
            {
                "document_id": doc_id,
                "document_title": doc_title,
                "composite_readiness": composite.model_dump(),
                "six_pillar_assessments": validated_pillars,
            },
            indent=2,
        )

        return Event(
            output=synthesis_input,
            state={
                "pillar_assessments": validated_pillars,
                "composite_score": composite.model_dump(),
            },
        )


def self_evaluation_quality_gate(ctx: Context, node_input: Any) -> Event:
    """Critic gate verifying 6-pillar completeness, evidence grounding, and GCP actions."""
    with tracer.start_as_current_span("waf.workflow.self_eval_gate") as span:
        pillars_raw: dict[str, dict[str, Any]] = dict(
            ctx.state.get("pillar_assessments") or {}
        )
        pillar_models = {
            k: PillarAssessmentOutput(**v) for k, v in pillars_raw.items()
        }
        attempt = int(ctx.state.get("revision_attempt", 0))

        try:
            synthesis_model = (
                node_input
                if isinstance(node_input, CrossPillarSynthesisOutput)
                else CrossPillarSynthesisOutput(**dict(node_input))
            )
            verdict = evaluate_synthesis_quality(
                pillar_outputs=pillar_models,
                synthesis=synthesis_model,
            )
            prev_dump = synthesis_model.model_dump()
        except Exception as exc:
            # Convert schema validation failure into an automatic self-healing revision request
            from app.guardrails import SelfEvalVerdict

            verdict = SelfEvalVerdict(
                passed=False,
                score=0.2,
                missing_pillars=[],
                critique_feedback=f"Synthesis schema validation failed: {exc}. Produce complete valid fields.",
            )
            prev_dump = dict(node_input) if isinstance(node_input, dict) else {}

        span.set_attribute("waf.self_eval.passed", verdict.passed)
        span.set_attribute("waf.self_eval.score", verdict.score)
        span.set_attribute("waf.self_eval.attempt", attempt)

        if not verdict.passed and attempt < MAX_CRITIC_REVISIONS:
            next_attempt = attempt + 1
            logger.info(
                "Self-evaluation gate requested synthesis revision",
                extra={
                    "event_type": "self_evaluation_loop",
                    "metadata": {
                        "attempt": next_attempt,
                        "feedback": verdict.critique_feedback,
                    },
                },
            )
            revision_prompt = json.dumps(
                {
                    "critic_revision_request": verdict.critique_feedback,
                    "previous_synthesis": prev_dump,
                    "composite_readiness": ctx.state.get("composite_score"),
                    "six_pillar_assessments": pillars_raw,
                },
                indent=2,
            )
            return Event(
                output=revision_prompt,
                route="revise",
                state={
                    "revision_attempt": next_attempt,
                    "self_eval_verdict": {
                        "passed": verdict.passed,
                        "score": verdict.score,
                        "feedback": verdict.critique_feedback,
                    },
                },
            )

        approved_bundle = {
            "synthesis": prev_dump,
            "self_evaluation": {
                "passed": verdict.passed,
                "score": verdict.score,
                "attempts": attempt + 1,
                "feedback": verdict.critique_feedback,
            },
        }
        next_route = (
            "human_gate" if bool(ctx.state.get("require_human_signoff")) else "approved"
        )
        return Event(
            output=approved_bundle,
            route=next_route,
            state={
                "self_eval_verdict": approved_bundle["self_evaluation"],
            },
        )


async def human_signoff_workflow_gate(ctx: Context, node_input: dict[str, Any]):
    """Resumable ADK 2.0 `RequestInput` HITL gate pausing workflow execution for human sign-off."""
    interrupt_id = "waf_workflow_architect_signoff"
    if interrupt_id not in ctx.resume_inputs:
        comp = dict(ctx.state.get("composite_score") or {})
        yield RequestInput(
            interrupt_id=interrupt_id,
            message=(
                f"Human-in-the-Loop Sign-Off Required: Composite WAF Readiness is "
                f"{comp.get('final_composite_score', 'N/A')}/100 "
                f"({comp.get('readiness_tier', 'UNKNOWN')}). Approve final publication?"
            ),
        )
        return

    decision = ctx.resume_inputs[interrupt_id]
    yield Event(
        output={**node_input, "human_signoff_decision": decision},
        state={"human_signoff_decision": decision},
    )


def render_markdown_waf_report(report_data: dict[str, Any]) -> str:
    """Format the validated 6-pillar assessment and roadmap into structured Markdown."""
    inv = report_data["inventory"]
    comp = report_data["composite_score"]
    pillars: dict[str, dict[str, Any]] = report_data["pillar_assessments"]
    synth = report_data["synthesis"]
    self_eval = report_data["self_evaluation"]

    lines: list[str] = [
        f"# GCP Well-Architected Framework Assessment: {inv.get('document_title')}",
        "",
        f"- **Document ID:** `{inv.get('document_id')}` | **Environment:** `{inv.get('target_environment')}`",
        f"- **Composite Readiness Score:** **{comp.get('final_composite_score')}/100** "
        f"(Weighted Raw: {comp.get('weighted_raw_score')}, P0 Penalty: -{comp.get('critical_gap_penalty')})",
        f"- **Readiness Tier:** **`{comp.get('readiness_tier')}`** "
        f"(P0 Blockers: {comp.get('total_p0_gaps')}, P1 High: {comp.get('total_p1_gaps')})",
        f"- **Detected GCP Services:** {', '.join(inv.get('detected_gcp_services') or ['None explicitly named'])}",
        f"- **Self-Evaluation Quality Score:** {self_eval.get('score')} ({'PASS' if self_eval.get('passed') else 'REVIEWED'})",
        "",
        "## Executive Summary",
        synth.get("executive_summary", ""),
        "",
        "## 6-Pillar Readiness Scorecard",
        "| GCP WAF Pillar | Score | P0 Gaps | P1 Gaps | Posture Summary |",
        "|---|---:|---:|---:|---|",
    ]

    for p_key in ALL_WAF_PILLARS:
        p_data = pillars.get(p_key, {})
        gaps = p_data.get("identified_gaps", [])
        p0_c = sum(1 for g in gaps if g.get("severity") == "P0")
        p1_c = sum(1 for g in gaps if g.get("severity") == "P1")
        summary_one_line = str(p_data.get("maturity_summary", "")).replace("\n", " ")
        lines.append(
            f"| **{PILLAR_DISPLAY_NAMES[p_key]}** | **{p_data.get('pillar_score', 0)}/100** "
            f"| {p0_c} | {p1_c} | {summary_one_line} |"
        )

    lines.extend(["", "## Detailed Dimension Gap Analysis & GCP Recommendations"])
    for p_key in ALL_WAF_PILLARS:
        p_data = pillars.get(p_key, {})
        lines.append(f"### {PILLAR_DISPLAY_NAMES[p_key]} ({p_data.get('pillar_score', 0)}/100)")
        strengths = p_data.get("strengths") or []
        if strengths:
            lines.append(f"- **Strengths:** {'; '.join(strengths[:4])}")
        if p_data.get("ai_ml_perspective_notes"):
            lines.append(f"- **AI & ML Perspective:** {p_data['ai_ml_perspective_notes']}")
        gaps = p_data.get("identified_gaps") or []
        if not gaps:
            lines.append("- **Identified Gaps:** None — meets all evaluated controls.")
        else:
            for gap in gaps:
                lines.append(
                    f"- **[{gap.get('severity')}] {gap.get('control_id')} — {gap.get('gap_title')}**\n"
                    f"  - *Evidence:* {gap.get('document_evidence')}\n"
                    f"  - *Risk:* {gap.get('architectural_risk')}\n"
                    f"  - *Recommended GCP Improvement:* {gap.get('recommended_gcp_improvement')}"
                )
        lines.append("")

    tradeoffs = synth.get("cross_pillar_tradeoffs") or []
    if tradeoffs:
        lines.append("## Cross-Pillar Trade-Off Analysis")
        for item in tradeoffs:
            involved = ", ".join(item.get("pillars_involved", []))
            lines.append(
                f"- **{involved}:** {item.get('tension_description')} -> "
                f"**Resolution:** {item.get('balanced_gcp_resolution')}"
            )
        lines.append("")

    lines.append("## Prioritized Google Cloud Remediation Roadmap")
    for phase in synth.get("prioritized_roadmap") or []:
        lines.append(f"### {phase.get('phase_name')} (`{phase.get('priority')}`)")
        for act in phase.get("actions") or []:
            lines.append(f"- {act}")
        lines.append(f"- *Expected Outcome:* {phase.get('expected_outcome')}")
        lines.append("")

    quick_wins = synth.get("quick_wins") or []
    if quick_wins:
        lines.append("## High-ROI Quick Wins (< 1 Week)")
        for qw in quick_wins:
            lines.append(f"- {qw}")

    return "\n".join(lines)


def format_final_waf_report(ctx: Context, node_input: dict[str, Any]):
    """Emit both the rendered Markdown message and structured output dictionary."""
    report_payload = {
        "status": "success",
        "inventory": dict(ctx.state.get("workflow_inventory") or {}),
        "composite_score": dict(ctx.state.get("composite_score") or {}),
        "pillar_assessments": dict(ctx.state.get("pillar_assessments") or {}),
        "synthesis": node_input.get("synthesis", {}),
        "self_evaluation": node_input.get("self_evaluation", {}),
        "human_signoff_decision": node_input.get("human_signoff_decision"),
    }
    markdown = render_markdown_waf_report(report_payload)
    report_payload["formatted_markdown_report"] = markdown
    yield Event(message=markdown)
    yield Event(output=report_payload)


def create_waf_assessment_workflow(
    *,
    pillar_nodes: tuple[Any, ...] | None = None,
    synthesizer_node: Any | None = None,
) -> Workflow:
    """Construct the ADK 2.0 `Workflow` graph for 6-pillar GCP WAF assessment.

    Accepts optional node overrides so deterministic unit tests can verify graph
    fan-out, JoinNode fan-in, self-evaluation revision loops, and HITL resume
    offline without live LLM calls.
    """
    prepare_node = FunctionNode(
        name="prepare_waf_assessment_bundle",
        func=prepare_waf_assessment_bundle,
        retry_config=RetryConfig(max_attempts=2),
    )

    branches = pillar_nodes or tuple(
        create_workflow_pillar_node(p) for p in ALL_WAF_PILLARS
    )
    join_all = JoinNode(name="merge_all_six_pillars")

    score_node = FunctionNode(
        name="score_and_persist_pillars",
        func=score_and_persist_pillars,
        retry_config=RetryConfig(max_attempts=2),
    )

    synth_node = synthesizer_node or create_cross_pillar_synthesizer_node()

    critic_gate = FunctionNode(
        name="self_evaluation_quality_gate",
        func=self_evaluation_quality_gate,
    )

    hitl_gate = FunctionNode(
        name="human_signoff_workflow_gate",
        func=human_signoff_workflow_gate,
    )

    final_node = FunctionNode(
        name="format_final_waf_report",
        func=format_final_waf_report,
    )

    return Workflow(
        name="waf_assessment_workflow",
        description="Parallel 6-pillar GCP Well-Architected Framework assessment graph workflow.",
        edges=[
            (START, prepare_node),
            (prepare_node, branches),
            (branches, join_all),
            (join_all, score_node),
            (score_node, synth_node),
            (synth_node, critic_gate),
            (
                critic_gate,
                {
                    "revise": synth_node,
                    "human_gate": hitl_gate,
                    "approved": final_node,
                },
            ),
            (hitl_gate, final_node),
        ],
    )


async def execute_waf_workflow_in_process(
    *,
    document_text: str,
    document_title: str = "Submitted Technical Architecture Document",
    target_environment: str = "production",
) -> dict[str, Any]:
    """Run `create_waf_assessment_workflow()` end-to-end with security & audit plugins attached."""
    workflow = create_waf_assessment_workflow()
    wf_app = App(
        name="waf_workflow_runner",
        root_agent=workflow,
        resumability_config=ResumabilityConfig(is_resumable=True),
        plugins=[
            WafSecurityAndPolicyPlugin(),
            ObservabilityAndAuditPlugin(name="waf_workflow_audit_plugin"),
        ],
    )
    runner = InMemoryRunner(app=wf_app)
    session = await runner.session_service.create_session(
        app_name=wf_app.name, user_id="workflow-orchestrator"
    )
    request_json = json.dumps(
        {
            "document_text": document_text,
            "document_title": document_title,
            "target_environment": target_environment,
            "require_human_signoff": False,
        }
    )

    final_output: dict[str, Any] | None = None
    async for event in runner.run_async(
        user_id="workflow-orchestrator",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part(text=request_json)]
        ),
    ):
        ev_out = getattr(event, "output", None)
        if isinstance(ev_out, dict) and "formatted_markdown_report" in ev_out:
            final_output = ev_out

    if final_output is None:
        raise RuntimeError("Workflow completed without producing a final WAF report.")
    return final_output
