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

"""Factory Functions for the 6 GCP Well-Architected Specialist Agents & Synthesizer.

Uses factory functions per ADK 2.0's single-parent composition contract so fresh
specialist `LlmAgent` instances can be wired both as parallel graph nodes inside
`Workflow` and as `mode="task"` specialist sub-agents under `root_agent`.
"""

from __future__ import annotations

from google.adk.agents import Agent, LlmAgent
from google.genai import types

from app.model_router import build_gemini_model_for_tier, select_tier_for_pillar
from app.prompts import (
    SYNTHESIZER_STATIC_CONSTITUTION,
    build_pillar_specialist_constitution,
)
from app.schemas import (
    ALL_WAF_PILLARS,
    PILLAR_DISPLAY_NAMES,
    CrossPillarSynthesisOutput,
    PillarAssessmentOutput,
    WafPillar,
)
from app.tools import (
    retrieve_waf_pillar_control_checklist,
    search_historical_architecture_assessments,
)


def create_workflow_pillar_node(pillar: WafPillar) -> LlmAgent:
    """Create a schema-constrained `LlmAgent` node for parallel ADK 2.0 `Workflow` fan-out."""
    routing = select_tier_for_pillar(pillar)
    display_name = PILLAR_DISPLAY_NAMES[pillar]
    return LlmAgent(
        name=f"wf_{pillar}",
        description=f"Evaluates a technical document against the GCP WAF {display_name} pillar.",
        model=build_gemini_model_for_tier(routing.tier),
        static_instruction=build_pillar_specialist_constitution(pillar),
        instruction=(
            f"Assess the provided technical architecture specification strictly for the "
            f"'{display_name}' (`{pillar}`) dimension using the included WAF checklist "
            f"controls. Return a complete `PillarAssessmentOutput` JSON object."
        ),
        output_schema=PillarAssessmentOutput,
        output_key=f"pillar_result_{pillar}",
        generate_content_config=types.GenerateContentConfig(
            temperature=0.1,
            http_options=types.HttpOptions(timeout=60_000),
        ),
    )


def create_cross_pillar_synthesizer_node() -> LlmAgent:
    """Create the Pro-tier `LlmAgent` node synthesizing cross-pillar trade-offs and roadmaps."""
    return LlmAgent(
        name="cross_pillar_gap_synthesizer",
        description="Synthesizes 6-pillar WAF assessments into trade-offs and a phased GCP roadmap.",
        model=build_gemini_model_for_tier("pro"),
        static_instruction=SYNTHESIZER_STATIC_CONSTITUTION,
        instruction=(
            "Synthesize the 6 completed GCP Well-Architected pillar assessments and "
            "composite readiness score provided in the input into an executive gap "
            "analysis, cross-pillar trade-off resolution, and phased GCP remediation roadmap."
        ),
        output_schema=CrossPillarSynthesisOutput,
        output_key="cross_pillar_synthesis",
        generate_content_config=types.GenerateContentConfig(
            temperature=0.15,
            http_options=types.HttpOptions(timeout=60_000),
        ),
    )


def create_task_pillar_specialist(pillar: WafPillar) -> Agent:
    """Create an ADK 2.0 `mode='task'` specialist sub-agent for targeted Coordinator delegation."""
    routing = select_tier_for_pillar(pillar)
    display_name = PILLAR_DISPLAY_NAMES[pillar]
    return Agent(
        name=f"{pillar}_specialist",
        mode="task",
        description=(
            f"Focused GCP Well-Architected Framework specialist for {display_name} "
            f"(`{pillar}`). Delegate here when the user asks a targeted deep-dive "
            f"question specifically about {display_name}."
        ),
        model=build_gemini_model_for_tier(routing.tier),
        static_instruction=build_pillar_specialist_constitution(pillar),
        instruction=(
            f"Retrieve the `{pillar}` WAF control checklist with "
            f"`retrieve_waf_pillar_control_checklist` first, analyze the user's "
            f"question or architecture snippet, and finish the task with structured "
            f"evidence-backed GCP recommendations."
        ),
        tools=[
            retrieve_waf_pillar_control_checklist,
            search_historical_architecture_assessments,
        ],
        generate_content_config=types.GenerateContentConfig(
            temperature=0.15,
            http_options=types.HttpOptions(timeout=60_000),
        ),
    )


def create_all_task_pillar_subagents() -> list[Agent]:
    """Build fresh instances of all 6 WAF pillar `mode='task'` sub-agents for `root_agent`."""
    return [create_task_pillar_specialist(p) for p in ALL_WAF_PILLARS]
