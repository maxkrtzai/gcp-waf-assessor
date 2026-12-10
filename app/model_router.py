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

"""Strategic Model Routing Across Fast-Lite, Flash, and Pro Reasoning Tiers.

Routes agent workloads to the optimal Gemini model tier based on task cognitive
complexity, latency targets, and token economics, wrapped with ADK 2.0's
`FallbackModel` for automatic multi-model resilience:
- `fast_lite` (`gemini-2.5-flash-lite`): Event history summarization and triage.
- `flash` (`gemini-3.8-flash`): High-throughput parallel WAF pillar checklist reviews.
- `pro` (`gemini-3.1-pro-preview` -> fallback `gemini-3.8-flash`): Deep security/SAIF
  threat analysis, cross-pillar trade-off resolution, and multi-phase roadmap planning.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Literal

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import Gemini
from google.adk.models._fallback_model import FallbackModel
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from opentelemetry import trace

from app.schemas import WafPillar

logger = logging.getLogger("gcp_waf_assessor.routing")
tracer = trace.get_tracer("gcp_waf_assessor.routing")

ModelTier = Literal["fast_lite", "flash", "pro"]

_COMPLEX_PLANNING_KEYWORDS: tuple[str, ...] = (
    "trade-off",
    "tradeoff",
    "multi-region",
    "zero trust",
    "vpc-sc",
    "saif",
    "compliance",
    "hipaa",
    "pci",
    "fedramp",
    "synthesize",
    "roadmap",
    "compare all",
    "comprehensive",
    "full assessment",
)


@dataclass(frozen=True)
class RoutingDecision:
    """Explicit record of why a request or agent was routed to a specific Gemini tier."""

    tier: ModelTier
    primary_model: str
    fallback_model: str | None
    rationale: str


def get_fast_lite_model_id() -> str:
    return os.environ.get("WAF_FAST_LITE_MODEL", "gemini-2.5-flash-lite")


def get_specialist_flash_model_id() -> str:
    return os.environ.get("WAF_SPECIALIST_FLASH_MODEL", "gemini-3.8-flash")


def get_planning_pro_model_id() -> str:
    return os.environ.get("WAF_PLANNING_PRO_MODEL", "gemini-3.1-pro-preview")


def build_gemini_model_for_tier(tier: ModelTier) -> BaseLlm:
    """Construct a resilient ADK `BaseLlm` instance for the requested model tier."""
    retry_opts = types.HttpRetryOptions(attempts=3)
    flash_id = get_specialist_flash_model_id()
    lite_id = get_fast_lite_model_id()
    pro_id = get_planning_pro_model_id()

    if tier == "fast_lite":
        return FallbackModel(
            models=[
                Gemini(model=lite_id, retry_options=retry_opts),
                Gemini(model=flash_id, retry_options=retry_opts),
            ]
        )
    if tier == "pro":
        return FallbackModel(
            models=[
                Gemini(model=pro_id, retry_options=retry_opts),
                Gemini(model=flash_id, retry_options=retry_opts),
            ]
        )
    return Gemini(model=flash_id, retry_options=retry_opts)


def select_tier_for_pillar(pillar: WafPillar) -> RoutingDecision:
    """Assign each WAF specialist agent to Flash or Pro according to reasoning depth."""
    flash_id = get_specialist_flash_model_id()
    pro_id = get_planning_pro_model_id()
    if pillar == "security_compliance":
        return RoutingDecision(
            tier="pro",
            primary_model=pro_id,
            fallback_model=flash_id,
            rationale=(
                "Security, Privacy, Compliance & SAIF threat modeling requires deep "
                "multi-control reasoning across IAM, Zero Trust, CMEK, and prompt security."
            ),
        )
    return RoutingDecision(
        tier="flash",
        primary_model=flash_id,
        fallback_model=None,
        rationale=(
            f"Pillar '{pillar}' checklist evaluation runs in parallel fan-out; "
            "Gemini Flash delivers optimal latency and cost-efficiency."
        ),
    )


def classify_prompt_routing(prompt_text: str) -> RoutingDecision:
    """Dynamically classify an incoming user prompt into `fast_lite`, `flash`, or `pro`."""
    cleaned = prompt_text.strip()
    lower = cleaned.lower()
    words = len(cleaned.split())
    flash_id = get_specialist_flash_model_id()
    pro_id = get_planning_pro_model_id()
    lite_id = get_fast_lite_model_id()

    matched_keywords = [kw for kw in _COMPLEX_PLANNING_KEYWORDS if kw in lower]
    if words >= 180 or len(matched_keywords) >= 2:
        return RoutingDecision(
            tier="pro",
            primary_model=pro_id,
            fallback_model=flash_id,
            rationale=(
                f"Complex architectural planning/document input detected "
                f"(words={words}, signals={matched_keywords[:3]}); routing to Pro tier."
            ),
        )
    if words <= 20 and not matched_keywords:
        return RoutingDecision(
            tier="fast_lite",
            primary_model=lite_id,
            fallback_model=flash_id,
            rationale=f"Short conversational/triage query (words={words}); fast tier eligible.",
        )
    return RoutingDecision(
        tier="flash",
        primary_model=flash_id,
        fallback_model=None,
        rationale=f"Standard interactive architecture query (words={words}); routing to Flash tier.",
    )


async def dynamic_coordinator_routing_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """ADK `before_model_callback` dynamically selecting model tier & thinking budget."""
    latest_user_text = ""
    for content in reversed(llm_request.contents or []):
        if content.role == "user":
            for part in content.parts or []:
                if part.text:
                    latest_user_text = part.text
                    break
        if latest_user_text:
            break

    decision = classify_prompt_routing(latest_user_text)
    with tracer.start_as_current_span("waf.model_routing") as span:
        span.set_attribute("waf.routing.tier", decision.tier)
        span.set_attribute("waf.routing.primary_model", decision.primary_model)
        span.set_attribute("waf.routing.rationale", decision.rationale)

    callback_context.state["last_model_routing_decision"] = {
        "tier": decision.tier,
        "primary_model": decision.primary_model,
        "fallback_model": decision.fallback_model,
        "rationale": decision.rationale,
    }
    logger.info(
        "Strategic model routing decision computed",
        extra={
            "event_type": "model_routing",
            "model": decision.primary_model,
            "metadata": {
                "tier": decision.tier,
                "fallback_model": decision.fallback_model,
                "rationale": decision.rationale,
            },
        },
    )
    return None
