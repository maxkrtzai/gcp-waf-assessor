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

"""Structured JSON Logging, Intent-vs-Outcome Audit Capture, and OpenTelemetry Tracing.

Provides:
1. `StructuredCloudJsonFormatter`: Emits single-line Google Cloud Logging JSON
   records enriched with OpenTelemetry `trace_id` and `span_id` (zero `print()` calls).
2. `ObservabilityAndAuditPlugin`: Runner-wide ADK 2.0 `BasePlugin` that explicitly
   records paired `phase="INTENT"` (before agent/model/tool) and `phase="OUTCOME"`
   (after agent/model/tool + error) structured audit events correlated via `correlation_id`.
3. Distributed OpenTelemetry spans linking end-to-end execution across agents and tools,
   with active PII redaction on every logged payload.
"""

from __future__ import annotations

from collections import deque
import datetime
import json
import logging
import os
import sys
import time
import uuid
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.pii_redaction import PiiRedactingLogFilter, get_pii_scrubber
from app.schemas import ToolErrorResponse

_AUDIT_RING_BUFFER: deque[dict[str, Any]] = deque(maxlen=500)
_IN_MEMORY_SPAN_EXPORTER: InMemorySpanExporter | None = None
_OBSERVABILITY_CONFIGURED = False


class StructuredCloudJsonFormatter(logging.Formatter):
    """Formats Python LogRecords as Google Cloud Logging structured JSON."""

    def __init__(self) -> None:
        super().__init__()
        self._scrubber = get_pii_scrubber()
        self._project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id_hex = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else ""
        )
        span_id_hex = (
            format(span_ctx.span_id, "016x")
            if span_ctx and span_ctx.is_valid
            else ""
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.timezone.utc
            ).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": self._scrubber.scrub_str(record.getMessage()),
        }

        if not trace_id_hex and hasattr(record, "otel_trace_id"):
            trace_id_hex = str(getattr(record, "otel_trace_id") or "")
        if not span_id_hex and hasattr(record, "otel_span_id"):
            span_id_hex = str(getattr(record, "otel_span_id") or "")

        if trace_id_hex:
            payload["trace_id"] = trace_id_hex
            if self._project_id and self._project_id != "your-gcp-project-id":
                payload["logging.googleapis.com/trace"] = (
                    f"projects/{self._project_id}/traces/{trace_id_hex}"
                )
        if span_id_hex:
            payload["span_id"] = span_id_hex
            payload["logging.googleapis.com/spanId"] = span_id_hex

        for field_name in (
            "event_type",
            "phase",
            "correlation_id",
            "agent_name",
            "session_id",
            "invocation_id",
            "tool_name",
            "model",
            "intended_action",
            "actual_outcome",
            "status",
            "intent_vs_outcome_match",
            "duration_ms",
            "metadata",
        ):
            if hasattr(record, field_name):
                val = getattr(record, field_name)
                if val is not None:
                    payload[field_name] = self._scrubber.redact_value(val)

        if record.exc_info:
            payload["exception"] = self._scrubber.scrub_str(
                self.formatException(record.exc_info)
            )

        _AUDIT_RING_BUFFER.append(payload)
        return json.dumps(payload, default=str)


def configure_structured_observability() -> logging.Logger:
    """Configure structured JSON logging with active PII redaction for `gcp_waf_assessor`."""
    global _OBSERVABILITY_CONFIGURED
    root_pkg_logger = logging.getLogger("gcp_waf_assessor")
    if _OBSERVABILITY_CONFIGURED:
        return root_pkg_logger

    root_pkg_logger.setLevel(logging.INFO)
    root_pkg_logger.propagate = False

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.addFilter(PiiRedactingLogFilter())
    handler.setFormatter(StructuredCloudJsonFormatter())
    root_pkg_logger.handlers = [handler]

    _OBSERVABILITY_CONFIGURED = True
    return root_pkg_logger


def ensure_local_tracer_provider() -> InMemorySpanExporter | None:
    """Install an OpenTelemetry SDK TracerProvider if no SDK provider is active yet.

    Leaves ADK's `get_fast_api_app` OTLP TracerProvider untouched when already set.
    """
    global _IN_MEMORY_SPAN_EXPORTER
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return _IN_MEMORY_SPAN_EXPORTER

    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": os.environ.get("OTEL_SERVICE_NAME", "gcp-waf-assessor"),
                "service.version": os.environ.get("AGENT_VERSION", "0.1.0"),
            }
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _IN_MEMORY_SPAN_EXPORTER = exporter
    return exporter


def get_recent_audit_events() -> list[dict[str, Any]]:
    """Return captured structured JSON audit records for diagnostics and unit tests."""
    return list(_AUDIT_RING_BUFFER)


def clear_recent_audit_events() -> None:
    """Clear the in-memory ring buffer (used in isolated unit test cases)."""
    _AUDIT_RING_BUFFER.clear()


class ObservabilityAndAuditPlugin(BasePlugin):
    """Runner-wide ADK 2.0 plugin recording paired INTENT and OUTCOME events + OTel spans."""

    def __init__(self, name: str = "waf_observability_audit_plugin") -> None:
        super().__init__(name=name)
        self._logger = configure_structured_observability()
        self._tracer = trace.get_tracer("gcp_waf_assessor.audit")
        self._scrubber = get_pii_scrubber()
        self._inflight: dict[str, tuple[str, float, Any]] = {}

    def _start_tracking(
        self, key: str, span_name: str, attrs: dict[str, Any]
    ) -> tuple[str, str, str]:
        ensure_local_tracer_provider()
        active_tracer = trace.get_tracer("gcp_waf_assessor.audit")
        correlation_id = f"corr-{uuid.uuid4().hex[:12]}"
        span = active_tracer.start_span(span_name)
        span.set_attribute("waf.correlation_id", correlation_id)
        for k, v in attrs.items():
            if v is not None:
                span.set_attribute(k, str(v))
        sctx = span.get_span_context()
        t_hex = format(sctx.trace_id, "032x") if sctx and sctx.is_valid else ""
        s_hex = format(sctx.span_id, "016x") if sctx and sctx.is_valid else ""
        self._inflight[key] = (correlation_id, time.perf_counter(), span)
        return correlation_id, t_hex, s_hex

    def _finish_tracking(
        self, key: str, outcome_status: str, extra_attrs: dict[str, Any] | None = None
    ) -> tuple[str, float, str, str]:
        entry = self._inflight.pop(key, None)
        if entry is None:
            return f"corr-{uuid.uuid4().hex[:12]}", 0.0, "", ""
        correlation_id, started_at, span = entry
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        sctx = span.get_span_context()
        t_hex = format(sctx.trace_id, "032x") if sctx and sctx.is_valid else ""
        s_hex = format(sctx.span_id, "016x") if sctx and sctx.is_valid else ""
        try:
            span.set_attribute("waf.outcome_status", outcome_status)
            span.set_attribute("waf.duration_ms", duration_ms)
            if extra_attrs:
                for k, v in extra_attrs.items():
                    if v is not None:
                        span.set_attribute(k, str(v))
        finally:
            span.end()
        return correlation_id, duration_ms, t_hex, s_hex

    async def before_agent_callback(
        self, *, agent: Any, callback_context: CallbackContext
    ) -> None:
        agent_name = getattr(agent, "name", callback_context.agent_name)
        inv_id = getattr(callback_context, "invocation_id", "unknown")
        sess_id = getattr(getattr(callback_context, "session", None), "id", "unknown")
        track_key = f"agent:{inv_id}:{agent_name}"
        corr_id, t_hex, s_hex = self._start_tracking(
            track_key,
            f"waf.agent.{agent_name}",
            {"gen_ai.agent.name": agent_name, "waf.invocation_id": inv_id},
        )
        self._logger.info(
            "Agent execution intent recorded",
            extra={
                "event_type": "agent_lifecycle",
                "phase": "INTENT",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "session_id": sess_id,
                "invocation_id": inv_id,
                "intended_action": f"invoke_agent:{agent_name}",
            },
        )
        return None

    async def after_agent_callback(
        self, *, agent: Any, callback_context: CallbackContext
    ) -> None:
        agent_name = getattr(agent, "name", callback_context.agent_name)
        inv_id = getattr(callback_context, "invocation_id", "unknown")
        sess_id = getattr(getattr(callback_context, "session", None), "id", "unknown")
        track_key = f"agent:{inv_id}:{agent_name}"
        corr_id, duration_ms, t_hex, s_hex = self._finish_tracking(track_key, "success")
        self._logger.info(
            "Agent execution outcome recorded",
            extra={
                "event_type": "agent_lifecycle",
                "phase": "OUTCOME",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "session_id": sess_id,
                "invocation_id": inv_id,
                "intended_action": f"invoke_agent:{agent_name}",
                "actual_outcome": f"agent_completed:{agent_name}",
                "status": "success",
                "intent_vs_outcome_match": True,
                "duration_ms": duration_ms,
            },
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        agent_name = callback_context.agent_name
        inv_id = getattr(callback_context, "invocation_id", "unknown")
        model_name = str(getattr(llm_request, "model", "default"))
        track_key = f"model:{inv_id}:{agent_name}"
        corr_id, t_hex, s_hex = self._start_tracking(
            track_key,
            f"waf.llm.{agent_name}",
            {"gen_ai.request.model": model_name, "gen_ai.agent.name": agent_name},
        )
        self._logger.info(
            "LLM generation intent recorded",
            extra={
                "event_type": "model_call",
                "phase": "INTENT",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "invocation_id": inv_id,
                "model": model_name,
                "intended_action": f"generate_content:{model_name}",
                "metadata": {"contents_turns": len(llm_request.contents or [])},
            },
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        agent_name = callback_context.agent_name
        inv_id = getattr(callback_context, "invocation_id", "unknown")
        track_key = f"model:{inv_id}:{agent_name}"
        usage = getattr(llm_response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        cand_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        corr_id, duration_ms, t_hex, s_hex = self._finish_tracking(
            track_key,
            "success",
            {
                "gen_ai.usage.input_tokens": prompt_tokens,
                "gen_ai.usage.output_tokens": cand_tokens,
            },
        )
        self._logger.info(
            "LLM generation outcome recorded",
            extra={
                "event_type": "model_call",
                "phase": "OUTCOME",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "invocation_id": inv_id,
                "actual_outcome": "model_response_received",
                "status": "success",
                "intent_vs_outcome_match": True,
                "duration_ms": duration_ms,
                "metadata": {
                    "prompt_tokens": prompt_tokens,
                    "candidate_tokens": cand_tokens,
                },
            },
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "unknown_tool")
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        inv_id = getattr(tool_context, "invocation_id", "unknown")
        track_key = f"tool:{inv_id}:{agent_name}:{tool_name}"
        corr_id, t_hex, s_hex = self._start_tracking(
            track_key,
            f"waf.tool_audit.{tool_name}",
            {"gen_ai.tool.name": tool_name, "gen_ai.agent.name": agent_name},
        )
        sanitized_args = self._scrubber.redact_value(tool_args)
        # Compact oversized document_text in audit log metadata
        if isinstance(sanitized_args, dict) and "document_text" in sanitized_args:
            doc_str = str(sanitized_args["document_text"])
            if len(doc_str) > 240:
                sanitized_args = {
                    **sanitized_args,
                    "document_text": f"{doc_str[:240]}... [len={len(doc_str)}]",
                }
        self._logger.info(
            "Tool invocation intent recorded",
            extra={
                "event_type": "tool_execution",
                "phase": "INTENT",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "invocation_id": inv_id,
                "tool_name": tool_name,
                "intended_action": f"execute_tool:{tool_name}",
                "metadata": {"sanitized_args": sanitized_args},
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "unknown_tool")
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        inv_id = getattr(tool_context, "invocation_id", "unknown")
        track_key = f"tool:{inv_id}:{agent_name}:{tool_name}"

        result_status = (
            str(result.get("status", "success"))
            if isinstance(result, dict)
            else "success"
        )
        matched_intent = result_status not in ("error", "blocked")
        corr_id, duration_ms, t_hex, s_hex = self._finish_tracking(
            track_key, result_status
        )
        self._logger.info(
            "Tool invocation outcome recorded",
            extra={
                "event_type": "tool_execution",
                "phase": "OUTCOME",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "invocation_id": inv_id,
                "tool_name": tool_name,
                "intended_action": f"execute_tool:{tool_name}",
                "actual_outcome": f"tool_returned:{result_status}",
                "status": result_status,
                "intent_vs_outcome_match": matched_intent,
                "duration_ms": duration_ms,
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "unknown_tool")
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        inv_id = getattr(tool_context, "invocation_id", "unknown")
        track_key = f"tool:{inv_id}:{agent_name}:{tool_name}"
        corr_id, duration_ms, t_hex, s_hex = self._finish_tracking(
            track_key, "exception"
        )
        self._logger.error(
            "Tool raised exception; returning guided recovery instructions to LLM",
            extra={
                "event_type": "tool_execution",
                "phase": "OUTCOME",
                "correlation_id": corr_id,
                "otel_trace_id": t_hex,
                "otel_span_id": s_hex,
                "agent_name": agent_name,
                "invocation_id": inv_id,
                "tool_name": tool_name,
                "intended_action": f"execute_tool:{tool_name}",
                "actual_outcome": f"exception:{type(error).__name__}",
                "status": "error",
                "intent_vs_outcome_match": False,
                "duration_ms": duration_ms,
            },
        )
        return ToolErrorResponse(
            error_code="UNEXPECTED_TOOL_EXCEPTION",
            message=f"Tool '{tool_name}' encountered {type(error).__name__}: {self._scrubber.scrub_str(str(error))}",
            recovery_instructions=(
                f"Verify the arguments passed to `{tool_name}` match its schema and retry "
                "with valid inputs, or continue using already retrieved context."
            ),
        ).model_dump()
