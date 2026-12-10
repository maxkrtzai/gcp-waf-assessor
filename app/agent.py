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

"""Root Coordinator Agent and ADK 2.0 `App` Wiring for `gcp-waf-assessor`.

Integrates:
- `root_agent` (`gcp_waf_assessor`): Executive Coordinator `LlmAgent` with static
  XML constitution, dynamic model routing, sliding-window context compaction,
  `PreloadMemoryTool`, async non-blocking memory consolidation, and 6 `mode='task'`
  specialist sub-agents + parallel ADK 2.0 `Workflow` tool.
- `app`: Resumable ADK 2.0 `App` configured with `EventsCompactionConfig`,
  `ResumabilityConfig(is_resumable=True)`, `WafSecurityAndPolicyPlugin`,
  `ObservabilityAndAuditPlugin`, and optional `BigQueryAgentAnalyticsPlugin`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.compaction import (
    build_context_cache_config,
    build_events_compaction_config,
    sliding_window_compaction_callback,
)
from app.guardrails import WafSecurityAndPolicyPlugin
from app.memory import schedule_async_memory_consolidation_callback
from app.model_router import (
    build_gemini_model_for_tier,
    dynamic_coordinator_routing_callback,
    get_specialist_flash_model_id,
)
from app.observability import (
    ObservabilityAndAuditPlugin,
    configure_structured_observability,
)
from app.prompts import (
    COORDINATOR_DYNAMIC_INSTRUCTION,
    COORDINATOR_STATIC_CONSTITUTION,
)
from app.specialists import create_all_task_pillar_subagents
from app.tools import (
    calculate_waf_composite_readiness_score,
    ingest_technical_architecture_document,
    persist_dimension_gap_assessment,
    publish_approved_remediation_roadmap_tool,
    retrieve_waf_pillar_control_checklist,
    run_comprehensive_waf_assessment_workflow,
    search_historical_architecture_assessments,
)

logger = configure_structured_observability()

MODEL = get_specialist_flash_model_id()


async def initialize_coordinator_state_callback(
    callback_context: CallbackContext,
) -> None:
    """Initialize all templated session state keys on the first turn to prevent KeyErrors."""
    defaults: dict[str, Any] = {
        "active_document_id": "none",
        "active_document_title": "No document ingested yet",
        "retrieved_pillars": [],
        "persisted_pillar_assessments": {},
    }
    for key, default_val in defaults.items():
        if key not in callback_context.state:
            callback_context.state[key] = default_val
    return None


async def coordinator_before_model_pipeline(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Run sliding-window token compaction followed by strategic model routing."""
    await sliding_window_compaction_callback(callback_context, llm_request)
    await dynamic_coordinator_routing_callback(callback_context, llm_request)
    return None


def _build_app_plugins() -> list[BasePlugin]:
    """Assemble runner-wide security, audit/tracing, and optional BigQuery analytics plugins."""
    plugins: list[BasePlugin] = [
        WafSecurityAndPolicyPlugin(),
        ObservabilityAndAuditPlugin(),
    ]

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    enable_bq_plugin = os.environ.get("ENABLE_BQ_ANALYTICS", "").lower() in (
        "true",
        "1",
        "yes",
    ) or bool(os.environ.get("BQ_ANALYTICS_DATASET_ID"))

    if project_id and project_id != "your-gcp-project-id" and enable_bq_plugin:
        try:
            from google.adk.plugins.bigquery_agent_analytics_plugin import (
                BigQueryAgentAnalyticsPlugin,
                BigQueryLoggerConfig,
            )
            from google.cloud import bigquery

            dataset_id = os.environ.get(
                "BQ_ANALYTICS_DATASET_ID", "adk_agent_analytics"
            )
            location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-east1")
            if location == "global":
                location = "us-east1"

            bq_client = bigquery.Client(project=project_id)
            bq_client.create_dataset(f"{project_id}.{dataset_id}", exists_ok=True)
            plugins.append(
                BigQueryAgentAnalyticsPlugin(
                    project_id=project_id,
                    dataset_id=dataset_id,
                    location=location,
                    config=BigQueryLoggerConfig(
                        gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                        connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                    ),
                )
            )
        except Exception as exc:
            logger.warning(
                "Optional BigQueryAgentAnalyticsPlugin skipped",
                extra={
                    "event_type": "bq_analytics_init_skipped",
                    "metadata": {"reason": type(exc).__name__},
                },
            )
    return plugins


# Keep name="gcp_waf_assessor" synchronized with agents-cli-manifest.yaml
root_agent = Agent(
    name="gcp_waf_assessor",
    description=(
        "Principal Google Cloud Well-Architected Framework (WAF) Multi-Agent Assessment "
        "Coordinator evaluating technical documents across all 6 WAF pillars + AI/ML."
    ),
    model=build_gemini_model_for_tier("pro"),
    static_instruction=COORDINATOR_STATIC_CONSTITUTION,
    instruction=COORDINATOR_DYNAMIC_INSTRUCTION,
    tools=[
        PreloadMemoryTool(),
        run_comprehensive_waf_assessment_workflow,
        ingest_technical_architecture_document,
        retrieve_waf_pillar_control_checklist,
        calculate_waf_composite_readiness_score,
        persist_dimension_gap_assessment,
        search_historical_architecture_assessments,
        publish_approved_remediation_roadmap_tool,
    ],
    sub_agents=create_all_task_pillar_subagents(),
    before_agent_callback=initialize_coordinator_state_callback,
    before_model_callback=coordinator_before_model_pipeline,
    after_agent_callback=schedule_async_memory_consolidation_callback,
    generate_content_config=types.GenerateContentConfig(
        temperature=0.15,
        http_options=types.HttpOptions(timeout=90_000),
    ),
)

# Keep name="app" synchronized with the `app/` agent directory for ADK serving & eval
app = App(
    name="app",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    events_compaction_config=build_events_compaction_config(),
    context_cache_config=build_context_cache_config(),
    plugins=_build_app_plugins(),
)
