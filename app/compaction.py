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

"""Context Bloat Management, History Compaction, and Gemini Context Caching.

Combines three complementary Google Cloud & ADK 2.0 context-management mechanisms:
1. Native ADK `EventsCompactionConfig` + `LlmEventSummarizer` using a lightweight
   Flash-Lite model to summarize older session events when token thresholds cross.
2. Optional Gemini `ContextCacheConfig` builder for explicit prefix caching.
3. Deterministic `SlidingWindowTokenCompactor` (`before_model_callback`) that trims
   bloated intermediate tool outputs in long multi-turn reviews before model dispatch.
"""

from __future__ import annotations

import logging
import os

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

logger = logging.getLogger("gcp_waf_assessor.compaction")

DEFAULT_TOKEN_THRESHOLD = 24_000
DEFAULT_EVENT_RETENTION_SIZE = 6
DEFAULT_MAX_REQUEST_CHARS = 96_000


def estimate_content_tokens(contents: list[types.Content] | None) -> int:
    """Fast deterministic token approximation (~4 chars per token across parts)."""
    if not contents:
        return 0
    total_chars = 0
    for content in contents:
        for part in content.parts or []:
            if part.text:
                total_chars += len(part.text)
            elif part.function_response:
                total_chars += len(str(part.function_response.response))
            elif part.function_call:
                total_chars += len(str(part.function_call.args))
    return max(1, total_chars // 4)


def build_events_compaction_config(
    *,
    summarizer_model: str | None = None,
    token_threshold: int = DEFAULT_TOKEN_THRESHOLD,
    event_retention_size: int = DEFAULT_EVENT_RETENTION_SIZE,
) -> EventsCompactionConfig:
    """Create ADK 2.0 `EventsCompactionConfig` backed by a fast Flash-Lite summarizer."""
    lite_model = summarizer_model or os.environ.get(
        "WAF_FAST_LITE_MODEL", "gemini-2.5-flash-lite"
    )
    summarizer = LlmEventSummarizer(
        llm=Gemini(
            model=lite_model,
            retry_options=types.HttpRetryOptions(attempts=3),
        )
    )
    return EventsCompactionConfig(
        token_threshold=token_threshold,
        event_retention_size=event_retention_size,
        summarizer=summarizer,
    )


def build_context_cache_config(
    *,
    min_tokens: int = 4096,
    ttl_seconds: int = 1800,
    cache_intervals: int = 10,
) -> ContextCacheConfig:
    """Create Gemini `ContextCacheConfig` for static instruction and schema caching."""
    return ContextCacheConfig(
        min_tokens=min_tokens,
        ttl_seconds=ttl_seconds,
        cache_intervals=cache_intervals,
    )


class SlidingWindowTokenCompactor:
    """Deterministic sliding-window guard preventing oversized prompts from exceeding budgets."""

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_TOKEN_THRESHOLD,
        preserve_head_turns: int = 1,
        preserve_tail_turns: int = 4,
    ) -> None:
        self.max_tokens = max_tokens
        self.preserve_head_turns = preserve_head_turns
        self.preserve_tail_turns = preserve_tail_turns

    def compact_contents(self, contents: list[types.Content]) -> tuple[list[types.Content], bool]:
        """Compact middle conversational turns when estimated tokens exceed `max_tokens`."""
        est_tokens = estimate_content_tokens(contents)
        if est_tokens <= self.max_tokens:
            return contents, False

        min_keep = self.preserve_head_turns + self.preserve_tail_turns
        if len(contents) <= min_keep:
            # Truncate individual oversized text parts in older turns while keeping the latest turn intact
            compacted_short: list[types.Content] = []
            for idx, item in enumerate(contents):
                if idx == len(contents) - 1:
                    compacted_short.append(item)
                    continue
                new_parts: list[types.Part] = []
                for part in item.parts or []:
                    if part.text and len(part.text) > 4000:
                        new_parts.append(
                            types.Part(
                                text=f"{part.text[:3500]}\n...[compacted {len(part.text) - 3500} chars for context budget]..."
                            )
                        )
                    else:
                        new_parts.append(part)
                compacted_short.append(types.Content(role=item.role, parts=new_parts))
            return compacted_short, True

        head = contents[: self.preserve_head_turns]
        middle = contents[self.preserve_head_turns : -self.preserve_tail_turns]
        tail = contents[-self.preserve_tail_turns :]

        summary_snippets: list[str] = []
        for turn in middle:
            for part in turn.parts or []:
                if part.text:
                    snippet = part.text.strip().replace("\n", " ")[:180]
                    summary_snippets.append(f"[{turn.role}] {snippet}")
                elif part.function_call:
                    summary_snippets.append(f"[tool_call] {part.function_call.name}")

        bridge_text = (
            "[Context Compaction Summary — middle history condensed to prevent context bloat]\n"
            + "\n".join(summary_snippets[:12])
        )
        bridge_turn = types.Content(
            role="user",
            parts=[types.Part(text=bridge_text)],
        )
        compacted = [*head, bridge_turn, *tail]
        logger.info(
            "Applied sliding-window context compaction",
            extra={
                "event_type": "history_compaction",
                "metadata": {
                    "original_turns": len(contents),
                    "compacted_turns": len(compacted),
                    "estimated_tokens_before": est_tokens,
                    "estimated_tokens_after": estimate_content_tokens(compacted),
                },
            },
        )
        return compacted, True


_DEFAULT_COMPACTOR = SlidingWindowTokenCompactor()


async def sliding_window_compaction_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """ADK `before_model_callback` applying sliding-window token compaction."""
    if llm_request.contents:
        compacted, changed = _DEFAULT_COMPACTOR.compact_contents(list(llm_request.contents))
        if changed:
            llm_request.contents = compacted
            callback_context.state["last_compaction_applied"] = True
    return None
