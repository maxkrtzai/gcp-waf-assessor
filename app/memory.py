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

"""Asynchronous Background Memory Generation and Consolidation Pipeline.

Prevents UI and streaming latency blocking by offloading expensive post-turn
memory operations—PII scrubbing, ADK Memory Bank / `SqliteMemoryService`
ingestion, and persistent SQLite vector embedding consolidation—onto background
`asyncio.Task` workers managed by `AsyncMemoryConsolidator`.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from opentelemetry import trace

from app.knowledge_store import get_knowledge_store
from app.pii_redaction import get_pii_scrubber

logger = logging.getLogger("gcp_waf_assessor.memory")
tracer = trace.get_tracer("gcp_waf_assessor.memory")


class AsyncMemoryConsolidator:
    """Non-blocking background task manager for session memory extraction & vector indexing."""

    def __init__(self) -> None:
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._completed_count: int = 0
        self._scrubber = get_pii_scrubber()

    @property
    def pending_count(self) -> int:
        return len(self._pending_tasks)

    @property
    def completed_count(self) -> int:
        return self._completed_count

    def schedule_consolidation(
        self,
        *,
        callback_context: CallbackContext | None = None,
        session_id: str,
        user_id: str,
        consolidated_summary: str,
    ) -> asyncio.Task[str]:
        """Fire-and-forget an async background consolidation job without blocking the turn."""
        task = asyncio.create_task(
            self._run_consolidation_job(
                callback_context=callback_context,
                session_id=session_id,
                user_id=user_id,
                consolidated_summary=consolidated_summary,
            ),
            name=f"waf_async_memory_{session_id[:8]}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        self._pending_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Background memory consolidation encountered an error",
                extra={
                    "event_type": "async_memory_consolidation",
                    "phase": "OUTCOME",
                    "status": "error",
                    "metadata": {"error_type": type(exc).__name__},
                },
            )
        else:
            self._completed_count += 1

    async def _run_consolidation_job(
        self,
        *,
        callback_context: CallbackContext | None,
        session_id: str,
        user_id: str,
        consolidated_summary: str,
    ) -> str:
        with tracer.start_as_current_span("waf.memory.async_consolidate") as span:
            span.set_attribute("waf.session_id", session_id)
            scrubbed_summary = self._scrubber.scrub_str(consolidated_summary)
            logger.info(
                "Starting background async memory consolidation",
                extra={
                    "event_type": "async_memory_consolidation",
                    "phase": "INTENT",
                    "session_id": session_id,
                    "intended_action": "consolidate_session_memory",
                },
            )

            # Offload synchronous SQLite vector indexing to a worker thread so the event loop stays responsive
            store = get_knowledge_store()
            note_id = await asyncio.to_thread(
                store.store_consolidated_memory_note,
                session_id=session_id,
                user_id=user_id,
                summary_text=scrubbed_summary,
            )

            # Sync session into ADK Memory Bank / SqliteMemoryService when attached
            if callback_context is not None:
                try:
                    await callback_context.add_session_to_memory()
                except ValueError:
                    # InMemoryRunner without explicit memory_service skips gracefully
                    pass
                except Exception as exc:
                    logger.warning(
                        "ADK memory service sync skipped cleanly",
                        extra={
                            "event_type": "async_memory_warning",
                            "metadata": {"reason": type(exc).__name__},
                        },
                    )

            span.set_attribute("waf.memory_note_id", note_id)
            logger.info(
                "Completed background async memory consolidation",
                extra={
                    "event_type": "async_memory_consolidation",
                    "phase": "OUTCOME",
                    "session_id": session_id,
                    "actual_outcome": f"stored_memory_note:{note_id}",
                    "status": "success",
                    "intent_vs_outcome_match": True,
                },
            )
            return note_id

    async def flush(self, timeout: float = 10.0) -> None:
        """Await all in-flight background memory tasks (useful in tests and shutdown)."""
        if not self._pending_tasks:
            return
        await asyncio.wait(list(self._pending_tasks), timeout=timeout)


@functools.lru_cache(maxsize=1)
def get_memory_consolidator() -> AsyncMemoryConsolidator:
    """Return the singleton AsyncMemoryConsolidator."""
    return AsyncMemoryConsolidator()


async def schedule_async_memory_consolidation_callback(
    callback_context: CallbackContext,
) -> None:
    """ADK `after_agent_callback` that schedules background memory consolidation and returns immediately."""
    session = getattr(callback_context, "session", None)
    session_id = getattr(session, "id", "ephemeral-session")
    user_id = getattr(session, "user_id", "default-user")

    doc_title = str(callback_context.state.get("active_document_title", "Architecture Review"))
    comp_score = callback_context.state.get("latest_composite_score")
    if isinstance(comp_score, dict):
        summary = (
            f"Assessed '{doc_title}': composite score {comp_score.get('final_composite_score')}/100, "
            f"tier {comp_score.get('readiness_tier')}, P0 gaps={comp_score.get('total_p0_gaps')}."
        )
    else:
        checked = callback_context.state.get("retrieved_pillars", [])
        summary = f"Session update for '{doc_title}'; evaluated WAF pillars: {checked}."

    get_memory_consolidator().schedule_consolidation(
        callback_context=callback_context,
        session_id=session_id,
        user_id=user_id,
        consolidated_summary=summary,
    )
    return None
