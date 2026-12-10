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

"""Process-wide ADK session, artifact, and persistent memory services.

Registered under ``shared://`` so the ADK web routes, the A2A path, and any
in-process runners share unified session, artifact, and cross-session memory
storage across turns.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import (
    create_memory_service_from_options,
    create_session_service_from_options,
)

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"
MEMORY_SERVICE_URI = "shared://memory"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_PERSIST_DIR = Path(_AGENT_DIR) / ".persist_vector_store"


@functools.cache
def get_session_service():
    """Process-wide session service: explicit URI, Vertex AI Agent Engine, SQLite persistent, or in-memory."""
    if uri := os.environ.get("SESSION_SERVICE_URI"):
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=uri
        )
    if agent_engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

        return VertexAiSessionService(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION"),
            agent_engine_id=agent_engine_id,
        )
    if os.environ.get("USE_IN_MEMORY_SESSION", "").lower() in ("true", "1", "yes"):
        from google.adk.sessions.in_memory_session_service import InMemorySessionService

        return InMemorySessionService()

    # Durable local SQLite session store across turns and process restarts
    _PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    sqlite_uri = f"sqlite:///{_PERSIST_DIR / 'waf_sessions.db'}"
    return create_session_service_from_options(
        base_dir=_AGENT_DIR, session_service_uri=sqlite_uri
    )


@functools.cache
def get_memory_service():
    """Process-wide cross-session memory service: Vertex AI Memory Bank in cloud, SQLite locally."""
    if uri := os.environ.get("MEMORY_SERVICE_URI"):
        return create_memory_service_from_options(
            base_dir=_AGENT_DIR, memory_service_uri=uri
        )
    if agent_engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        from google.adk.memory.vertex_ai_memory_bank_service import (
            VertexAiMemoryBankService,
        )

        return VertexAiMemoryBankService(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION"),
            agent_engine_id=agent_engine_id,
        )

    _PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    sqlite_mem_uri = f"sqlite:///{_PERSIST_DIR / 'waf_memory.db'}"
    return create_memory_service_from_options(
        base_dir=_AGENT_DIR, memory_service_uri=sqlite_mem_uri
    )


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
_registry.register_memory_service("shared", lambda uri, **kw: get_memory_service())
