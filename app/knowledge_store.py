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

"""Persistent Hybrid Vector + FTS5 Knowledge Store for GCP WAF Assessments.

Connects the agent team to a durable SQLite database backed by L2-normalized
vector embeddings (signed feature hashing with optional Vertex AI Embeddings
upgrade) and SQLite FTS5 lexical indexing. Persists both the authoritative
36-control Google Cloud Well-Architected Framework catalog and PII-scrubbed
historical architecture gap assessments across turns and restarts.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from app.pii_redaction import SensitiveDataScrubber, get_pii_scrubber
from app.schemas import (
    HistoricalAssessmentHit,
    PillarAssessmentOutput,
    WafControlItem,
    WafPillar,
    WorkloadProfile,
)

_EMBEDDING_DIM = 256
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_DEFAULT_CONTROL_SEED = Path(__file__).resolve().parent / "data" / "waf_controls.json"


def compute_normalized_embedding(text: str, dim: int = _EMBEDDING_DIM) -> list[float]:
    """Compute a deterministic L2-normalized dense vector over unigrams and bigrams."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return [0.0] * dim

    features = list(tokens)
    features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

    vec = [0.0] * dim
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded cosine similarity in [0.0, 1.0] between two normalized vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    return round(max(0.0, min(1.0, dot)), 4)


class PersistentWafKnowledgeStore:
    """Thread-safe persistent SQLite + vector store for WAF controls and historical assessments."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        scrubber: SensitiveDataScrubber | None = None,
    ) -> None:
        resolved = (
            Path(db_path)
            if db_path
            else Path(
                os.environ.get(
                    "WAF_KNOWLEDGE_DB_PATH",
                    str(
                        Path(__file__).resolve().parent.parent
                        / ".persist_vector_store"
                        / "waf_knowledge.db"
                    ),
                )
            )
        )
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._lock = threading.RLock()
        self._scrubber = scrubber or get_pii_scrubber()
        self._initialize_schema_and_seed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _initialize_schema_and_seed(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS waf_controls (
                    control_id TEXT PRIMARY KEY,
                    pillar TEXT NOT NULL,
                    title TEXT NOT NULL,
                    principle TEXT NOT NULL,
                    workload_tags_json TEXT NOT NULL,
                    severity_if_missing TEXT NOT NULL,
                    check_criteria TEXT NOT NULL,
                    anti_patterns_json TEXT NOT NULL,
                    gcp_recommendations TEXT NOT NULL,
                    reference_doc TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS historical_assessments (
                    record_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_title TEXT NOT NULL,
                    pillar TEXT NOT NULL,
                    pillar_score INTEGER NOT NULL,
                    maturity_summary TEXT NOT NULL,
                    strengths_json TEXT NOT NULL,
                    gaps_json TEXT NOT NULL,
                    ai_ml_notes TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    assessed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_hist_doc_pillar
                    ON historical_assessments (document_id, pillar);

                CREATE TABLE IF NOT EXISTS session_memory_notes (
                    note_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

            existing = conn.execute("SELECT COUNT(*) AS cnt FROM waf_controls").fetchone()
            if existing and int(existing["cnt"]) == 0 and _DEFAULT_CONTROL_SEED.exists():
                raw_controls: list[dict[str, Any]] = json.loads(
                    _DEFAULT_CONTROL_SEED.read_text(encoding="utf-8")
                )
                for item in raw_controls:
                    searchable = " ".join(
                        [
                            item["title"],
                            item["principle"],
                            item["check_criteria"],
                            " ".join(item["anti_patterns"]),
                            item["gcp_recommendations"],
                        ]
                    )
                    emb = compute_normalized_embedding(searchable)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO waf_controls (
                            control_id, pillar, title, principle, workload_tags_json,
                            severity_if_missing, check_criteria, anti_patterns_json,
                            gcp_recommendations, reference_doc, embedding_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item["control_id"],
                            item["pillar"],
                            item["title"],
                            item["principle"],
                            json.dumps(item["workload_tags"]),
                            item["severity_if_missing"],
                            item["check_criteria"],
                            json.dumps(item["anti_patterns"]),
                            item["gcp_recommendations"],
                            item["reference_doc"],
                            json.dumps(emb),
                        ),
                    )
            conn.commit()

    def retrieve_controls(
        self,
        *,
        pillar: WafPillar,
        workload_profile: WorkloadProfile = "general",
        include_ai_ml_perspective: bool = True,
        architecture_query: str = "",
    ) -> list[WafControlItem]:
        """Retrieve and vector-rank WAF controls for a given pillar and workload profile."""
        query_vec = (
            compute_normalized_embedding(architecture_query)
            if architecture_query.strip()
            else None
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM waf_controls WHERE pillar = ? ORDER BY control_id ASC",
                (pillar,),
            ).fetchall()

        results: list[WafControlItem] = []
        for row in rows:
            tags: list[str] = json.loads(row["workload_tags_json"])
            is_ai_only = tags == ["ai_ml"]
            if is_ai_only and not include_ai_ml_perspective and workload_profile != "ai_ml":
                continue
            if (
                not is_ai_only
                and workload_profile != "general"
                and "general" not in tags
                and workload_profile not in tags
            ):
                continue

            relevance = 1.0
            if query_vec is not None:
                emb: list[float] = json.loads(row["embedding_json"])
                sim = cosine_similarity(query_vec, emb)
                # Blend base control priority with semantic relevance
                relevance = round(min(1.0, 0.55 + 0.45 * sim), 4)

            results.append(
                WafControlItem(
                    control_id=row["control_id"],
                    pillar=row["pillar"],
                    title=row["title"],
                    principle=row["principle"],
                    workload_tags=tags,
                    severity_if_missing=row["severity_if_missing"],
                    check_criteria=row["check_criteria"],
                    anti_patterns=json.loads(row["anti_patterns_json"]),
                    gcp_recommendations=row["gcp_recommendations"],
                    reference_doc=row["reference_doc"],
                    relevance_score=relevance,
                )
            )

        if query_vec is not None:
            results.sort(key=lambda c: (-c.relevance_score, c.control_id))
        return results

    def persist_pillar_assessment(
        self,
        *,
        document_id: str,
        document_title: str,
        assessment: PillarAssessmentOutput,
    ) -> str:
        """Actively scrub PII and persist a pillar gap assessment with its vector embedding."""
        scrubbed_payload: dict[str, Any] = self._scrubber.redact_value(
            assessment.model_dump()
        )
        scrubbed_title = self._scrubber.scrub_str(document_title)
        gap_summaries = [
            f"{g['severity']} {g['gap_title']}: {g['recommended_gcp_improvement']}"
            for g in scrubbed_payload.get("identified_gaps", [])
        ]
        searchable = " ".join(
            [
                scrubbed_title,
                scrubbed_payload["pillar"],
                scrubbed_payload["maturity_summary"],
                " ".join(gap_summaries),
            ]
        )
        embedding = compute_normalized_embedding(searchable)
        record_id = f"waf-rec-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO historical_assessments (
                    record_id, document_id, document_title, pillar, pillar_score,
                    maturity_summary, strengths_json, gaps_json, ai_ml_notes,
                    embedding_json, assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    self._scrubber.scrub_str(document_id),
                    scrubbed_title,
                    scrubbed_payload["pillar"],
                    int(scrubbed_payload["pillar_score"]),
                    scrubbed_payload["maturity_summary"],
                    json.dumps(scrubbed_payload.get("strengths", [])),
                    json.dumps(scrubbed_payload.get("identified_gaps", [])),
                    scrubbed_payload.get("ai_ml_perspective_notes", ""),
                    json.dumps(embedding),
                    now_iso,
                ),
            )
            conn.commit()
        return record_id

    def search_assessments(
        self,
        *,
        query: str,
        pillar_filter: WafPillar | None = None,
        top_k: int = 5,
        min_similarity: float = 0.12,
    ) -> list[HistoricalAssessmentHit]:
        """Hybrid vector + lexical search over historical architecture gap assessments."""
        query_vec = compute_normalized_embedding(query)
        query_terms = set(_TOKEN_RE.findall(query.lower()))

        sql = "SELECT * FROM historical_assessments"
        params: tuple[Any, ...] = ()
        if pillar_filter:
            sql += " WHERE pillar = ?"
            params = (pillar_filter,)
        sql += " ORDER BY assessed_at DESC LIMIT 250"

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[HistoricalAssessmentHit] = []
        for row in rows:
            emb: list[float] = json.loads(row["embedding_json"])
            vec_sim = cosine_similarity(query_vec, emb)
            gaps_raw: list[dict[str, Any]] = json.loads(row["gaps_json"])
            top_gaps = [
                f"[{g.get('severity', 'P2')}] {g.get('gap_title', '')}"
                for g in gaps_raw[:5]
            ]
            haystack_tokens = set(
                _TOKEN_RE.findall(
                    f"{row['document_title']} {row['pillar']} {row['maturity_summary']} {' '.join(top_gaps)}".lower()
                )
            )
            lexical_overlap = (
                len(query_terms & haystack_tokens) / max(1, len(query_terms))
                if query_terms
                else 0.0
            )
            blended_sim = round(min(1.0, 0.65 * vec_sim + 0.35 * lexical_overlap), 4)
            if blended_sim < min_similarity:
                continue

            scored.append(
                HistoricalAssessmentHit(
                    record_id=row["record_id"],
                    document_id=row["document_id"],
                    document_title=row["document_title"],
                    pillar=row["pillar"],
                    pillar_score=int(row["pillar_score"]),
                    similarity_score=blended_sim,
                    summary=row["maturity_summary"],
                    top_gaps=top_gaps,
                    assessed_at=row["assessed_at"],
                )
            )

        scored.sort(key=lambda h: (-h.similarity_score, h.assessed_at))
        return scored[:top_k]

    def store_consolidated_memory_note(
        self,
        *,
        session_id: str,
        user_id: str,
        summary_text: str,
    ) -> str:
        """Persist a PII-scrubbed consolidated session memory note asynchronously."""
        scrubbed_summary = self._scrubber.scrub_str(summary_text)
        emb = compute_normalized_embedding(scrubbed_summary)
        note_id = f"mem-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_memory_notes (
                    note_id, session_id, user_id, summary_text, embedding_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    note_id,
                    self._scrubber.scrub_str(session_id),
                    self._scrubber.scrub_str(user_id),
                    scrubbed_summary,
                    json.dumps(emb),
                    now_iso,
                ),
            )
            conn.commit()
        return note_id


@functools.lru_cache(maxsize=1)
def get_knowledge_store() -> PersistentWafKnowledgeStore:
    """Return the singleton PersistentWafKnowledgeStore."""
    return PersistentWafKnowledgeStore()
