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

"""Active PII and Sensitive Credential Scrubbing Pipeline.

Scrubs personally identifiable information (PII) and credentials across both
structured logging and persistent memory/database storage pipelines. Supports
Google Cloud Sensitive Data Protection (Cloud DLP API) when enabled, backed by
an always-on deterministic multi-pattern + Luhn credit-card scrubber so
sensitive tokens never reach logs, spans, SQLite vector stores, or Memory Bank.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from typing import Any

import google.auth
from google.auth.transport.requests import AuthorizedSession

# Deterministic high-precision patterns applied before and after optional Cloud DLP
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----[\s\S]+?-----END (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"
)
_GCP_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z\-_]{30,45}\b")
_BEARER_TOKEN_RE = re.compile(
    r"(?i)\b(Bearer\s+)[A-Za-z0-9\-._~+/]{20,}=*"
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret[_-]?key|client[_-]?secret|password|passwd|db[_-]?pass|access[_-]?token)\s*([:=])\s*['\"]?([^\s,'\"\}]{6,})['\"]?"
)
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_US_SSN_RE = re.compile(
    r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
)
_CREDIT_CARD_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)"
)

_DLP_INFO_TYPES: list[dict[str, str]] = [
    {"name": "EMAIL_ADDRESS"},
    {"name": "PHONE_NUMBER"},
    {"name": "US_SOCIAL_SECURITY_NUMBER"},
    {"name": "CREDIT_CARD_NUMBER"},
    {"name": "GCP_API_KEY"},
    {"name": "GCP_CREDENTIALS"},
    {"name": "AUTH_TOKEN"},
]


def _passes_luhn(digits_only: str) -> bool:
    """Validate 13-19 digit sequences with the Luhn checksum to avoid false positives."""
    if not (13 <= len(digits_only) <= 19) or not digits_only.isdigit():
        return False
    if len(set(digits_only)) == 1:
        return False
    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class SensitiveDataScrubber:
    """Active PII and secret redactor for logging, tracing, and persistent memory pipelines."""

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool | None = None,
        project_id: str | None = None,
    ) -> None:
        if enable_cloud_dlp is None:
            enable_cloud_dlp = os.environ.get("ENABLE_CLOUD_DLP", "").lower() in (
                "true",
                "1",
                "yes",
            )
        self._enable_cloud_dlp = enable_cloud_dlp
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")

    def redact_text(self, text: str) -> tuple[str, int]:
        """Scrub PII and secrets from text, returning `(redacted_text, redaction_count)`."""
        if not text:
            return text, 0

        redactions = 0

        def _count_sub(pattern: re.Pattern[str], repl: Any, value: str) -> str:
            nonlocal redactions
            new_val, count = pattern.subn(repl, value)
            redactions += count
            return new_val

        scrubbed = text
        scrubbed = _count_sub(_PEM_PRIVATE_KEY_RE, "[REDACTED_PRIVATE_KEY]", scrubbed)
        scrubbed = _count_sub(_GCP_API_KEY_RE, "[REDACTED_GCP_API_KEY]", scrubbed)
        scrubbed = _count_sub(_BEARER_TOKEN_RE, r"\1[REDACTED_AUTH_TOKEN]", scrubbed)
        scrubbed = _count_sub(
            _SECRET_ASSIGNMENT_RE,
            r"\1\2[REDACTED_SECRET]",
            scrubbed,
        )
        scrubbed = _count_sub(_US_SSN_RE, "[REDACTED_SSN]", scrubbed)
        scrubbed = _count_sub(_EMAIL_RE, "[REDACTED_EMAIL]", scrubbed)
        scrubbed = _count_sub(_PHONE_RE, "[REDACTED_PHONE]", scrubbed)

        def _replace_cc(match: re.Match[str]) -> str:
            nonlocal redactions
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if _passes_luhn(digits):
                redactions += 1
                return "[REDACTED_CREDIT_CARD]"
            return raw

        scrubbed = _CREDIT_CARD_CANDIDATE_RE.sub(_replace_cc, scrubbed)

        if (
            self._enable_cloud_dlp
            and self._project_id
            and self._project_id != "your-gcp-project-id"
        ):
            dlp_scrubbed = self._deidentify_via_cloud_dlp(scrubbed)
            if dlp_scrubbed != scrubbed:
                redactions += 1
                scrubbed = dlp_scrubbed

        return scrubbed, redactions

    def scrub_str(self, text: str) -> str:
        """Convenience wrapper returning only the scrubbed string."""
        scrubbed, _ = self.redact_text(text)
        return scrubbed

    def redact_value(self, value: Any) -> Any:
        """Recursively scrub strings inside dicts, lists, and tuples before storage/logging."""
        if isinstance(value, str):
            return self.scrub_str(value)
        if isinstance(value, dict):
            result: dict[Any, Any] = {}
            for k, v in value.items():
                key_lower = str(k).lower()
                if any(
                    sensitive_key in key_lower
                    for sensitive_key in (
                        "api_key",
                        "apikey",
                        "secret",
                        "password",
                        "passwd",
                        "private_key",
                        "authorization",
                        "access_token",
                    )
                ) and isinstance(v, str) and v:
                    result[k] = "[REDACTED_SECRET]"
                else:
                    result[k] = self.redact_value(v)
            return result
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value

    def _deidentify_via_cloud_dlp(self, text: str) -> str:
        """Call Google Cloud Sensitive Data Protection (DLP v2) deidentify_content."""
        parent = f"projects/{self._project_id}/locations/global"
        inspect_config = {"info_types": _DLP_INFO_TYPES, "min_likelihood": "POSSIBLE"}
        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {"primitive_transformation": {"replace_with_info_type_config": {}}}
                ]
            }
        }
        try:
            from google.cloud import dlp_v2  # type: ignore[import-untyped]

            client = dlp_v2.DlpServiceClient()
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "inspect_config": inspect_config,
                    "deidentify_config": deidentify_config,
                    "item": {"value": text},
                }
            )
            return response.item.value or text
        except ImportError:
            try:
                credentials, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                session = AuthorizedSession(credentials)
                resp = session.post(
                    f"https://dlp.googleapis.com/v2/{parent}/content:deidentify",
                    json={
                        "inspectConfig": inspect_config,
                        "deidentifyConfig": {
                            "infoTypeTransformations": {
                                "transformations": [
                                    {
                                        "primitiveTransformation": {
                                            "replaceWithInfoTypeConfig": {}
                                        }
                                    }
                                ]
                            }
                        },
                        "item": {"value": text},
                    },
                    timeout=5,
                )
                if resp.status_code == 200:
                    return resp.json().get("item", {}).get("value", text)
            except Exception:
                return text
        except Exception:
            return text
        return text


class PiiRedactingLogFilter(logging.Filter):
    """Python logging filter that actively scrubs PII from log messages and extra fields."""

    def __init__(self, scrubber: SensitiveDataScrubber | None = None) -> None:
        super().__init__()
        self._scrubber = scrubber or get_pii_scrubber()

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._scrubber.scrub_str(record.msg)
        if record.args:
            record.args = self._scrubber.redact_value(record.args)
        for attr in ("metadata", "sanitized_args", "sanitized_result", "details"):
            if hasattr(record, attr):
                setattr(record, attr, self._scrubber.redact_value(getattr(record, attr)))
        return True


@functools.lru_cache(maxsize=1)
def get_pii_scrubber() -> SensitiveDataScrubber:
    """Return the shared process-wide SensitiveDataScrubber."""
    return SensitiveDataScrubber()
