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

"""Secure Secret Management via Google Cloud Secret Manager.

Eliminates hardcoded API keys or credentials by resolving sensitive runtime
configuration exclusively from Cloud Run Secret Manager volume/env mounts or
directly from the Google Cloud Secret Manager API using Application Default
Credentials (Workload Identity / Agent Identity).
"""

from __future__ import annotations

import base64
import functools
import logging
import os
import re
from typing import Any

import google.auth
from google.auth.transport.requests import AuthorizedSession

logger = logging.getLogger("gcp_waf_assessor.secrets")

_SECRET_RESOURCE_PATTERN = re.compile(
    r"^projects/[^/]+/secrets/[^/]+(?:/versions/[^/]+)?$"
)


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be securely resolved."""


class SecretManagerConfigLoader:
    """Resolves application secrets via Google Cloud Secret Manager without hardcoded keys."""

    def __init__(self, project_id: str | None = None) -> None:
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self._cache: dict[str, str] = {}

    def _build_secret_version_name(self, secret_id: str, version: str = "latest") -> str:
        if _SECRET_RESOURCE_PATTERN.match(secret_id):
            if "/versions/" in secret_id:
                return secret_id
            return f"{secret_id}/versions/{version}"
        if not self._project_id or self._project_id == "your-gcp-project-id":
            raise SecretResolutionError(
                "GOOGLE_CLOUD_PROJECT must be set to resolve secrets from Secret Manager."
            )
        return f"projects/{self._project_id}/secrets/{secret_id}/versions/{version}"

    def get_secret(
        self,
        secret_id: str,
        *,
        injected_env_var: str | None = None,
        version: str = "latest",
        required: bool = False,
    ) -> str | None:
        """Retrieve a secret value securely from Cloud Run `--secrets` injection or Secret Manager.

        Args:
            secret_id: Secret Manager secret ID or resource path.
            injected_env_var: Optional environment variable populated at container start
                by Cloud Run / Agent Runtime `--secrets` mount.
            version: Secret version to access (defaults to 'latest').
            required: Whether to raise `SecretResolutionError` if unavailable.

        Returns:
            The resolved secret payload string, or `None` when optional and unset.
        """
        cache_key = f"{secret_id}:{version}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # 1. Prefer Cloud Run / Agent Runtime runtime-injected Secret Manager binding.
        if injected_env_var:
            injected_val = os.environ.get(injected_env_var)
            if injected_val:
                self._cache[cache_key] = injected_val
                logger.info(
                    "Resolved secret from runtime Secret Manager injection",
                    extra={
                        "event_type": "secret_access",
                        "secret_id": secret_id,
                        "source": "runtime_secret_injection",
                    },
                )
                return injected_val

        # 2. Fall back to direct Google Cloud Secret Manager API access via ADC when enabled.
        if os.environ.get("ENABLE_SECRET_MANAGER_API", "").lower() not in (
            "true",
            "1",
            "yes",
        ):
            if required:
                raise SecretResolutionError(
                    f"Secret '{secret_id}' not found in runtime injection and ENABLE_SECRET_MANAGER_API is not enabled."
                )
            return None

        try:
            resource_name = self._build_secret_version_name(secret_id, version=version)
            payload = self._access_secret_version(resource_name)
            self._cache[cache_key] = payload
            logger.info(
                "Resolved secret from Google Cloud Secret Manager API",
                extra={
                    "event_type": "secret_access",
                    "secret_id": secret_id,
                    "source": "secret_manager_api",
                },
            )
            return payload
        except Exception as exc:
            logger.warning(
                "Secret Manager lookup unavailable; falling back safely",
                extra={
                    "event_type": "secret_access_warning",
                    "secret_id": secret_id,
                    "reason": type(exc).__name__,
                },
            )
            if required:
                raise SecretResolutionError(
                    f"Unable to resolve required secret '{secret_id}' from Secret Manager."
                ) from exc
            return None

    def _access_secret_version(self, resource_name: str) -> str:
        """Access Secret Manager using google-cloud-secret-manager SDK or ADC REST."""
        try:
            from google.cloud import secretmanager  # type: ignore[import-untyped]

            client = secretmanager.SecretManagerServiceClient()
            response = client.access_secret_version(request={"name": resource_name})
            return response.payload.data.decode("utf-8")
        except ImportError:
            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            session = AuthorizedSession(credentials)
            url = f"https://secretmanager.googleapis.com/v1/{resource_name}:access"
            resp = session.get(url, timeout=10)
            resp.raise_for_status()
            body: dict[str, Any] = resp.json()
            encoded = body.get("payload", {}).get("data", "")
            return base64.b64decode(encoded).decode("utf-8")


@functools.lru_cache(maxsize=1)
def get_secret_loader() -> SecretManagerConfigLoader:
    """Return the singleton SecretManagerConfigLoader instance."""
    return SecretManagerConfigLoader()
