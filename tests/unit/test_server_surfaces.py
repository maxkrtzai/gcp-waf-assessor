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

"""In-Process ASGI Verification of FastAPI, ADK Session Routes, and A2A Agent Card."""

from __future__ import annotations

import os
import tempfile
import unittest

from google.adk.a2a.utils.agent_card_builder import AgentCardBuilder
import httpx


class TestFastApiAndA2aSurfaces(unittest.IsolatedAsyncioTestCase):
    """Verifies `app.fast_api_app:app` ADK routes, persistent sessions, and A2A card."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["SESSION_SERVICE_URI"] = f"sqlite:///{self._tmp.name}/srv_sess.db"
        os.environ["MEMORY_SERVICE_URI"] = f"sqlite:///{self._tmp.name}/srv_mem.db"
        from app.app_utils import services

        services.get_session_service.cache_clear()
        services.get_memory_service.cache_clear()

    async def asyncTearDown(self) -> None:
        from app.app_utils import services

        os.environ.pop("SESSION_SERVICE_URI", None)
        os.environ.pop("MEMORY_SERVICE_URI", None)
        services.get_session_service.cache_clear()
        services.get_memory_service.cache_clear()
        self._tmp.cleanup()

    async def test_fastapi_adk_routes_and_a2a_agent_card_builder(self) -> None:
        from app.agent import root_agent
        from app.app_utils.a2a import _add_v0_3_compat_interface, _default_capabilities
        from app.fast_api_app import app as fastapi_app

        # 1. Verify A2A AgentCard builds cleanly with both v1.0 and v0.3 interfaces
        card = await AgentCardBuilder(
            agent=root_agent,
            capabilities=_default_capabilities(),
            rpc_url="http://127.0.0.1:8000/a2a/app",
            agent_version="0.1.0",
        ).build()
        card = _add_v0_3_compat_interface(card)
        self.assertEqual(card.name, "gcp_waf_assessor")
        self.assertTrue(bool(card.skills))
        self.assertTrue(
            any(
                i.protocol_binding == "JSONRPC" and i.protocol_version == "0.3"
                for i in (card.supported_interfaces or [])
            )
        )

        # 2. Verify ADK FastAPI routes (/list-apps and SQLite persistent session creation)
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            apps_resp = await client.get("/list-apps")
            self.assertEqual(apps_resp.status_code, 200)
            self.assertIn("app", apps_resp.json())

            sess_resp = await client.post(
                "/apps/app/users/architect-01/sessions",
                json={"state": {"active_document_title": "Test Doc"}},
            )
            self.assertEqual(sess_resp.status_code, 200)
            self.assertTrue(bool(sess_resp.json().get("id")))


if __name__ == "__main__":
    unittest.main()
