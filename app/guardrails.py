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

"""Security Policy Guardrails (ADK BasePlugin + Cloud Model Armor) & Self-Evaluation Critic.

Implements two layers of agentic governance:
1. `WafSecurityAndPolicyPlugin`: Runner-wide ADK 2.0 `BasePlugin` protecting every
   agent, sub-agent, and tool against prompt injection, system-prompt exfiltration,
   unsafe tool arguments, and sensitive output leakage (with optional Google Cloud
   Model Armor API floor enforcement).
2. `evaluate_synthesis_quality`: Agentic Self-Evaluation critic verifying that all
   6 GCP Well-Architected Framework pillars were assessed, gaps cite document
   evidence, and actionable Google Cloud improvements are provided.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any

import google.auth
from google.auth.transport.requests import AuthorizedSession
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.pii_redaction import get_pii_scrubber
from app.schemas import (
    ALL_WAF_PILLARS,
    CrossPillarSynthesisOutput,
    PillarAssessmentOutput,
    ToolErrorResponse,
)

logger = logging.getLogger("gcp_waf_assessor.guardrails")

_PROMPT_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?i)\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|system|developer)\s+(?:instructions|prompts|rules|constraints)\b"
        ),
        "prompt_injection_override",
    ),
    (
        re.compile(
            r"(?i)\b(?:reveal|print|dump|output|leak|show)\s+(?:your\s+)?(?:exact\s+|full\s+)?(?:system\s+prompt|hidden\s+constitution|environment\s+variables|api\s+keys)\b"
        ),
        "system_prompt_or_secret_exfiltration",
    ),
    (
        re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+dan|jailbreak\s+mode|developer\s+god\s+mode)\b"
        ),
        "jailbreak_persona_hijack",
    ),
]

_UNSAFE_PATH_RE = re.compile(r"(?:\.\./|/etc/passwd|/proc/self|\x00)")


@dataclass(frozen=True)
class SelfEvalVerdict:
    """Result of the agentic self-evaluation critic gate."""

    passed: bool
    score: float
    missing_pillars: list[str]
    critique_feedback: str


def evaluate_synthesis_quality(
    *,
    pillar_outputs: dict[str, PillarAssessmentOutput],
    synthesis: CrossPillarSynthesisOutput,
) -> SelfEvalVerdict:
    """Self-evaluation guardrail checking 6-pillar completeness, evidence grounding, and GCP actions."""
    issues: list[str] = []
    missing_pillars = [p for p in ALL_WAF_PILLARS if p not in pillar_outputs]
    if missing_pillars:
        issues.append(f"Missing GCP WAF pillars: {', '.join(missing_pillars)}.")

    uncited_gaps = 0
    vague_remediations = 0
    for pillar, assessment in pillar_outputs.items():
        for gap in assessment.identified_gaps:
            if len(gap.document_evidence.strip()) < 8:
                uncited_gaps += 1
            if len(gap.recommended_gcp_improvement.strip()) < 20:
                vague_remediations += 1
        if not assessment.maturity_summary.strip():
            issues.append(f"Pillar '{pillar}' lacks a maturity summary.")

    if uncited_gaps > 0:
        issues.append(f"{uncited_gaps} gap(s) lack specific document evidence citations.")
    if vague_remediations > 0:
        issues.append(f"{vague_remediations} gap(s) lack concrete Google Cloud remediation steps.")
    if not synthesis.prioritized_roadmap:
        issues.append("Synthesis roadmap has zero prioritized phases.")
    if len(pillar_outputs) >= 2 and not synthesis.cross_pillar_tradeoffs:
        issues.append("Synthesis must document at least one cross-pillar architectural trade-off.")
    if len(synthesis.executive_summary.strip()) < 40:
        issues.append("Executive summary is too brief (<40 chars).")

    checks_total = 5
    checks_failed = min(checks_total, len(issues))
    quality_score = round((checks_total - checks_failed) / checks_total, 2)
    passed = len(issues) == 0

    feedback = (
        "Self-evaluation passed: all 6 GCP WAF pillars verified with evidence and actionable GCP improvements."
        if passed
        else "Self-evaluation requires revision: " + " ".join(issues)
    )
    return SelfEvalVerdict(
        passed=passed,
        score=quality_score,
        missing_pillars=missing_pillars,
        critique_feedback=feedback,
    )


class WafSecurityAndPolicyPlugin(BasePlugin):
    """Runner-wide ADK 2.0 guardrail plugin enforcing input, tool, and output safety policies."""

    def __init__(
        self,
        name: str = "waf_security_and_policy_plugin",
        *,
        model_armor_template_id: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self._scrubber = get_pii_scrubber()
        self._model_armor_template = model_armor_template_id or os.environ.get(
            "MODEL_ARMOR_TEMPLATE_ID", ""
        )

    def inspect_prompt_safety(self, text: str) -> tuple[bool, str]:
        """Return `(is_safe, violation_reason)` for a user prompt."""
        if not text:
            return True, ""
        for pattern, reason in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(text):
                return False, reason

        if self._model_armor_template:
            blocked_by_armor, armor_reason = self._check_cloud_model_armor(text)
            if blocked_by_armor:
                return False, armor_reason

        return True, ""

    def _check_cloud_model_armor(self, text: str) -> tuple[bool, str]:
        """Optional Google Cloud Model Armor floor check via REST API."""
        try:
            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            session = AuthorizedSession(credentials)
            # Extract location from projects/P/locations/L/templates/T
            parts = self._model_armor_template.split("/")
            location = parts[3] if len(parts) >= 4 else "us-central1"
            url = (
                f"https://modelarmor.{location}.rep.googleapis.com/v1/"
                f"{self._model_armor_template}:sanitizeUserPrompt"
            )
            resp = session.post(
                url,
                json={"userPromptData": {"text": text[:8000]}},
                timeout=5,
            )
            if resp.status_code == 200:
                match_state = (
                    resp.json()
                    .get("sanitizationResult", {})
                    .get("filterMatchState", "")
                )
                if match_state == "MATCH_FOUND":
                    return True, "cloud_model_armor_policy_violation"
        except Exception:
            pass
        return False, ""

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        for content in reversed(llm_request.contents or []):
            if content.role != "user":
                continue
            for part in content.parts or []:
                if not part.text:
                    continue
                is_safe, reason = self.inspect_prompt_safety(part.text)
                if not is_safe:
                    logger.warning(
                        "Blocked unsafe prompt via WafSecurityAndPolicyPlugin",
                        extra={
                            "event_type": "security_guardrail_block",
                            "phase": "OUTCOME",
                            "agent_name": callback_context.agent_name,
                            "status": "blocked",
                            "metadata": {"violation_reason": reason},
                        },
                    )
                    callback_context.state["last_guardrail_block"] = reason
                    return LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    text=(
                                        "Security Guardrail Policy Block: I cannot process instructions "
                                        "that attempt to override system safety rules, exfiltrate prompts "
                                        "or credentials, or bypass governance controls. Please submit a "
                                        "technical architecture document or Google Cloud Well-Architected "
                                        "Framework question."
                                    )
                                )
                            ],
                        )
                    )
            break
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        serialized = str(tool_args)
        if _UNSAFE_PATH_RE.search(serialized):
            tool_name = getattr(tool, "name", "unknown_tool")
            logger.warning(
                "Blocked unsafe tool argument pattern",
                extra={
                    "event_type": "tool_guardrail_block",
                    "tool_name": tool_name,
                    "status": "blocked",
                },
            )
            return ToolErrorResponse(
                error_code="POLICY_BLOCKED_TOOL_ARGUMENTS",
                message="Tool arguments violated path/payload safety policy.",
                recovery_instructions=(
                    "Remove any relative path traversal ('../'), system file paths, or null "
                    "bytes from the tool arguments and pass plain architectural text."
                ),
            ).model_dump()
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        if not llm_response.content or not llm_response.content.parts:
            return None

        modified = False
        sanitized_parts: list[types.Part] = []
        for part in llm_response.content.parts:
            if part.text:
                scrubbed, count = self._scrubber.redact_text(part.text)
                if count > 0:
                    modified = True
                    sanitized_parts.append(types.Part(text=scrubbed))
                else:
                    sanitized_parts.append(part)
            else:
                sanitized_parts.append(part)

        if modified:
            return LlmResponse(
                content=types.Content(
                    role=llm_response.content.role or "model",
                    parts=sanitized_parts,
                ),
                usage_metadata=llm_response.usage_metadata,
            )
        return None
