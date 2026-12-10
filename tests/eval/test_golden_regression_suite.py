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

"""Deterministic Golden Dataset Regression Suite for `gcp-waf-assessor`.

Runs statically reproducible end-to-end ADK 2.0 `Workflow` evaluations over the
synthetic golden architecture documents (`samples/*.md`) and `basic-dataset.json`
to detect regressions across scoring, 6-pillar fan-out, self-evaluation loops,
Human-in-the-Loop workflow interrupts, and structural rubric grading.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest

from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.request_input import RequestInput
from google.adk.runners import InMemoryRunner
from google.adk.workflow import FunctionNode
from google.genai import types

from app.guardrails import WafSecurityAndPolicyPlugin
from app.observability import ObservabilityAndAuditPlugin
from app.schemas import (
    ALL_WAF_PILLARS,
    CrossPillarSynthesisOutput,
    CrossPillarTradeOff,
    GapRecommendationItem,
    PillarAssessmentOutput,
    PrioritizedRoadmapPhase,
    WafPillar,
)
from app.workflow import create_waf_assessment_workflow
from tests.eval import waf_rubric_evaluator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _build_deterministic_pillar_node(pillar: WafPillar) -> FunctionNode:
    """Deterministic golden specialist node calibrated to detected architecture signals."""

    def _run_specialist(node_input: str) -> dict[str, Any]:
        bundle = json.loads(node_input)
        risks: list[str] = bundle.get("detected_risk_signals", [])
        doc_text: str = bundle.get("sanitized_architecture_document", "")

        if len(risks) >= 5:
            # Flawed architecture profile
            score = 28 if pillar in ("security_compliance", "reliability") else 36
            gaps = [
                GapRecommendationItem(
                    control_id=f"{pillar[:3].upper()}-01",
                    gap_title=f"Critical {pillar} architectural control gap",
                    severity="P0" if pillar in ("security_compliance", "reliability") else "P1",
                    compliance_status="NON_COMPLIANT",
                    document_evidence=risks[0] if risks else doc_text[:80],
                    architectural_risk="High production outage, security breach, or runaway cloud spend risk.",
                    recommended_gcp_improvement=(
                        "Migrate to Regional Cloud Run, AlloyDB/Cloud SQL HA with Private Service "
                        "Connect, Cloud Armor WAF, Secret Manager, BigQuery partitioning, and Model Armor."
                    ),
                    target_gcp_services=["Cloud Run", "Secret Manager", "Cloud Armor", "BigQuery"],
                )
            ]
            strengths: list[str] = []
        elif len(risks) == 0 and "alloydb" in doc_text.lower() and "model armor" in doc_text.lower():
            # Exemplary Well-Architected reference profile
            score = 93
            gaps = []
            strengths = [
                "Declarative Terraform IaC with WIF CI/CD and canary rollouts",
                "Zero Trust PSC, Cloud Armor, CMEK, Cloud DLP, and SAIF Model Armor",
            ]
        else:
            # Intermediate maturity lakehouse profile
            score = 72
            gaps = [
                GapRecommendationItem(
                    control_id=f"{pillar[:3].upper()}-04",
                    gap_title=f"Moderate {pillar} governance optimization needed",
                    severity="P2",
                    compliance_status="PARTIALLY_COMPLIANT",
                    document_evidence="Lifecycle transitions, partition filter enforcement, or Model Armor missing.",
                    architectural_risk="Elevated storage/query spend and unguarded internal copilot prompts.",
                    recommended_gcp_improvement=(
                        "Enable Cloud Storage Autoclass/lifecycle rules, set require_partition_filter=true "
                        "on BigQuery, enable Cloud DLP + Model Armor, and adopt Workload Identity Federation."
                    ),
                    target_gcp_services=["BigQuery", "Cloud Storage", "Model Armor"],
                )
            ]
            strengths = ["Managed Pub/Sub DLQs and autoscaled Dataflow Streaming Engine"]

        return PillarAssessmentOutput(
            pillar=pillar,
            pillar_score=score,
            maturity_summary=f"Evaluated {pillar} posture with deterministic golden calibration (score={score}).",
            strengths=strengths,
            identified_gaps=gaps,
            ai_ml_perspective_notes="Assessed Gemini routing, context caching, SAIF Model Armor, and HITL controls.",
        ).model_dump()

    return FunctionNode(name=f"wf_{pillar}", func=_run_specialist)


def _build_deterministic_synthesizer(*, fail_first_attempt: bool = False) -> FunctionNode:
    """Deterministic synthesizer node optionally exercising the Self-Eval revision loop."""
    calls = {"count": 0}

    def _synthesize(node_input: str) -> dict[str, Any]:
        calls["count"] += 1
        if fail_first_attempt and calls["count"] == 1:
            # Intentionally short summary (<30 chars) to trigger self_evaluation_quality_gate -> route='revise'
            return {
                "executive_summary": "Too short draft.",
                "cross_pillar_tradeoffs": [],
                "prioritized_roadmap": [
                    {
                        "phase_name": "Draft Phase",
                        "priority": "P1",
                        "actions": ["Draft action"],
                        "expected_outcome": "Draft",
                    }
                ],
                "quick_wins": [],
            }

        return CrossPillarSynthesisOutput(
            executive_summary=(
                "Comprehensive 6-pillar GCP Well-Architected synthesis completed with "
                "verified evidence citations, cross-pillar trade-off resolution, and "
                "prioritized Google Cloud remediation phases across Operational Excellence, "
                "Security, Reliability, Cost Optimization, Performance Optimization, and Sustainability."
            ),
            cross_pillar_tradeoffs=[
                CrossPillarTradeOff(
                    pillars_involved=["reliability", "cost_optimization"],
                    tension_description="Multi-zone HA databases and min-instances raise baseline compute spend.",
                    balanced_gcp_resolution="Pair Regional HA AlloyDB/Cloud SQL and Cloud Run with 1-year Flexible CUDs and scale-to-zero on non-critical paths.",
                ),
                CrossPillarTradeOff(
                    pillars_involved=["security_compliance", "performance_optimization"],
                    tension_description="Synchronous DLP & Model Armor inspection adds milliseconds per LLM turn.",
                    balanced_gcp_resolution="Keep lightweight regex/Model Armor inline and offload memory consolidation asynchronously.",
                ),
            ],
            prioritized_roadmap=[
                PrioritizedRoadmapPhase(
                    phase_name="Phase 1: Immediate P0 Security & SPOF Elimination (Days 1-14)",
                    priority="P0",
                    actions=[
                        "Migrate secrets to Secret Manager and adopt Workload Identity Federation",
                        "Eliminate single-zone SPOFs with Regional Cloud Run and HA Cloud SQL/AlloyDB behind PSC & Cloud Armor",
                        "Enforce Model Armor and ADK require_confirmation HITL gates on mutating AI tools",
                    ],
                    expected_outcome="Zero unauthenticated/public data exposure and HA resilience.",
                ),
                PrioritizedRoadmapPhase(
                    phase_name="Phase 2: FinOps, Performance & Sustainability Optimization (Days 15-45)",
                    priority="P1",
                    actions=[
                        "Partition and cluster BigQuery tables and enable Cloud Storage lifecycle rules",
                        "Decouple synchronous heavy processing with Cloud Pub/Sub and Memorystore caching",
                        "Route routine AI prompts to Gemini Flash with Context Caching in Low-CO2 high-CFE% regions",
                    ],
                    expected_outcome="Predictable latency, optimized cloud unit economics, and reduced carbon intensity.",
                ),
            ],
            quick_wins=[
                "Enable Cloud Billing Budgets and Carbon Footprint export to BigQuery",
                "Add 30-day retention expiration on raw telemetry buckets and tables",
            ],
        ).model_dump()

    return FunctionNode(name="cross_pillar_gap_synthesizer", func=_synthesize)


class TestGoldenRegressionSuite(unittest.IsolatedAsyncioTestCase):
    """End-to-end deterministic golden regression tests for `gcp-waf-assessor`."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["WAF_KNOWLEDGE_DB_PATH"] = os.path.join(
            self._tmp.name, "golden_waf.db"
        )
        from app.knowledge_store import get_knowledge_store

        get_knowledge_store.cache_clear()

    async def asyncTearDown(self) -> None:
        from app.knowledge_store import get_knowledge_store

        get_knowledge_store.cache_clear()
        self._tmp.cleanup()

    async def _run_golden_doc(
        self,
        doc_path: Path,
        *,
        fail_first_synth: bool = False,
        require_human_signoff: bool = False,
    ) -> tuple[dict[str, Any] | None, list[Any], InMemoryRunner, str]:
        wf = create_waf_assessment_workflow(
            pillar_nodes=tuple(
                _build_deterministic_pillar_node(p) for p in ALL_WAF_PILLARS
            ),
            synthesizer_node=_build_deterministic_synthesizer(
                fail_first_attempt=fail_first_synth
            ),
        )
        wf_app = App(
            name="golden_wf_app",
            root_agent=wf,
            resumability_config=ResumabilityConfig(is_resumable=True),
            plugins=[
                WafSecurityAndPolicyPlugin(),
                ObservabilityAndAuditPlugin(name="golden_audit_plugin"),
            ],
        )
        runner = InMemoryRunner(app=wf_app)
        session = await runner.session_service.create_session(
            app_name=wf_app.name, user_id="golden-eval-user"
        )
        payload = json.dumps(
            {
                "document_text": doc_path.read_text(encoding="utf-8"),
                "document_title": doc_path.stem,
                "target_environment": "production",
                "require_human_signoff": require_human_signoff,
            }
        )

        events: list[Any] = []
        final_report: dict[str, Any] | None = None
        async for ev in runner.run_async(
            user_id="golden-eval-user",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=payload)]),
        ):
            events.append(ev)
            out = getattr(ev, "output", None)
            if isinstance(out, dict) and "formatted_markdown_report" in out:
                final_report = out

        return final_report, events, runner, session.id

    async def test_flawed_fintech_architecture_scores_critical_rework_and_passes_rubric(
        self,
    ) -> None:
        report, _, _, _ = await self._run_golden_doc(
            SAMPLES_DIR / "sample_flawed_fintech_ai_architecture.md"
        )
        self.assertIsNotNone(report)
        assert report is not None
        comp = report["composite_score"]
        self.assertEqual(comp["readiness_tier"], "CRITICAL_REWORK_REQUIRED")
        self.assertLess(comp["final_composite_score"], 50.0)
        self.assertGreaterEqual(comp["total_p0_gaps"], 2)
        self.assertEqual(set(report["pillar_assessments"].keys()), set(ALL_WAF_PILLARS))

        # Grade against the golden dataset case 1 rubric
        dataset = json.loads(
            (PROJECT_ROOT / "tests/eval/datasets/basic-dataset.json").read_text(
                encoding="utf-8"
            )
        )
        case_0 = {
            **dataset["eval_cases"][0],
            "response": report["formatted_markdown_report"],
        }
        grade = waf_rubric_evaluator.evaluate(case_0)
        self.assertGreaterEqual(grade["score"], 0.90, msg=grade["explanation"])

    async def test_well_architected_reference_scores_production_ready(self) -> None:
        report, _, _, _ = await self._run_golden_doc(
            SAMPLES_DIR / "sample_well_architected_reference.md"
        )
        self.assertIsNotNone(report)
        assert report is not None
        comp = report["composite_score"]
        self.assertEqual(comp["readiness_tier"], "PRODUCTION_READY")
        self.assertGreaterEqual(comp["final_composite_score"], 85.0)
        self.assertEqual(comp["total_p0_gaps"], 0)

    async def test_lakehouse_migration_scores_intermediate_and_triggers_self_eval_loop(
        self,
    ) -> None:
        report, _, _, _ = await self._run_golden_doc(
            SAMPLES_DIR / "sample_data_lakehouse_migration.md",
            fail_first_synth=True,
        )
        self.assertIsNotNone(report)
        assert report is not None
        comp = report["composite_score"]
        self.assertEqual(comp["readiness_tier"], "CONDITIONAL_PASS")
        # Verify the self-evaluation critic loop caught the short draft on attempt 1 and passed on attempt 2!
        self.assertTrue(report["self_evaluation"]["passed"])
        self.assertEqual(report["self_evaluation"]["attempts"], 2)

    async def test_workflow_human_in_the_loop_pause_and_resume(self) -> None:
        report, events, _, _ = await self._run_golden_doc(
            SAMPLES_DIR / "sample_well_architected_reference.md",
            require_human_signoff=True,
        )
        # Workflow should pause at `human_signoff_workflow_gate` before emitting final report
        self.assertIsNone(report)
        interrupt_events = [e for e in events if isinstance(e, RequestInput)]
        self.assertTrue(
            len(interrupt_events) >= 1
            or any("Sign-Off Required" in str(getattr(e, "message", "")) for e in events)
        )


if __name__ == "__main__":
    unittest.main()
