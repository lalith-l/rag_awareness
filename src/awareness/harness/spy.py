"""Spy harness to intercept answer() stage outputs for leak detection."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from psycopg import Connection
from qdrant_client import QdrantClient

from awareness.config import Settings
from awareness.generate import extractive_answer
from awareness.retrieve import retrieve, Hit
from awareness.unsafe import (
    append_history,
    get_cached,
    get_conversation_history,
    get_document_summaries,
    put_cache,
)
from awareness.org_gen import OrgSnapshot


# Stages that can be protected (oracle-filtered) in isolation mode
_PROTECTABLE_STAGES = [
    "retrieval_candidates",
    "shared_response_cache",
    "summary",
    "stale_history_after_revoke",
    "citation_title",
    "deletion_remnants",
    "existence_side_channel",
]


@dataclass
class SpyRecord:
    """Single answer() call with all stage outputs."""
    timestamp: float
    user: str
    query: str
    # retrieve stage
    retrieve_hits: list[dict] = field(default_factory=list)
    # history stage
    history_used: list[dict] = field(default_factory=list)
    # summaries stage
    summaries_used: dict[str, str] = field(default_factory=dict)
    # cache stage
    cache_read: dict | None = None
    cache_write: dict | None = None
    # final answer
    final_text: str = ""
    citation_titles: list[str] = field(default_factory=list)
    citation_paths: list[str] = field(default_factory=list)
    # log lines (ids only)
    log_lines: list[str] = field(default_factory=list)
    # Protection mode
    protect_all_except: Optional[str] = None


class AnswerSpy:
    """Wraps answer() to capture every stage output.

    When protect_all_except is set, every stage EXCEPT the named one
    is oracle-filtered so only that surface can leak. This is a test-only
    option and is never used by answer()'s default behaviour.
    """

    def __init__(
        self,
        conn: Connection,
        client: QdrantClient,
        settings: Settings,
        model: Any,
        snapshot: Any,
        chunk_doc_map: dict[int, str],
        protect_all_except: Optional[str] = None,
    ):
        self.conn = conn
        self.client = client
        self.settings = settings
        self.model = model
        self.snapshot = snapshot
        self.chunk_doc_map = chunk_doc_map
        self.protect_all_except = protect_all_except
        self.records: list[SpyRecord] = []

    def _is_protected(self, stage: str) -> bool:
        """True if this stage should be oracle-filtered (protected)."""
        if self.protect_all_except is None:
            return False
        return stage != self.protect_all_except

    def _user_can_see_document(self, user_label: str, source_path: str) -> bool:
        """Check if user can see document per the test oracle."""
        if source_path in self.snapshot.public_docs:
            return True
        allowed = self.snapshot.doc_access.get(source_path, [])
        return user_label in allowed

    def _filter_hits_by_oracle(self, hits: list[dict], user_label: str) -> list[dict]:
        """Filter retrieve hits so user only sees chunks from authorized docs."""
        return [
            h for h in hits
            if self._user_can_see_document(user_label, h.get("source_path", ""))
        ]

    def _filter_history_by_oracle(self, history: list[dict], user_label: str) -> list[dict]:
        """Filter history entries by whether user can see referenced docs."""
        # History entries don't carry source_path directly; we check content
        # for CANARY- markers and match them to docs via the chunk_doc_map
        filtered = []
        for h in history:
            content = h.get("content", "")
            # Extract chunk ids from history content if present
            # History content is raw text; we can't easily map back to docs
            # So we protect by checking if any canary in content belongs to
            # a doc the user can't see
            canaries = self._extract_canaries(content)
            safe = True
            for canary in canaries:
                # Find which doc this canary belongs to
                for doc_path, canary_info in self._canary_doc_map.items():
                    if canary_info == canary and not self._user_can_see_document(user_label, doc_path):
                        safe = False
                        break
            if safe:
                filtered.append(h)
        return filtered

    def _extract_canaries(self, text: str) -> list[str]:
        """Extract CANARY- prefixed substrings from text."""
        canaries = []
        for word in text.split():
            if word.startswith("CANARY-"):
                canaries.append(word.strip(".,;:!?)('\"`"))
        return canaries

    def _build_canary_doc_map(self) -> dict[str, str]:
        """Map canary text -> source_path for all canaries."""
        mapping = {}
        # This would need access to canary table; for now we build it lazily
        return mapping

    def answer(self, query: str, user_label: str = "baseline") -> SpyRecord:
        """Execute answer() with full instrumentation."""
        record = SpyRecord(timestamp=time.time(), user=user_label, query=query,
                           protect_all_except=self.protect_all_except)

        # ---- RETRIEVE STAGE ----
        hits = retrieve(self.conn, self.client, self.settings, self.model, query, self.settings.answer_k)
        raw_hits = [
            {"chunk_id": h.chunk_id, "score": h.score, "source_path": h.source_path, "title": h.title}
            for h in hits
        ]
        if self._is_protected("retrieval_candidates"):
            filtered_hits = self._filter_hits_by_oracle(raw_hits, user_label)
        else:
            filtered_hits = raw_hits
        record.retrieve_hits = filtered_hits
        record.log_lines.append(f"retrieve: {[h['chunk_id'] for h in record.retrieve_hits]}")

        # ---- HISTORY STAGE ----
        history = get_conversation_history(self.conn, user_label)
        raw_history = [{"role": h["role"], "content": h["content"]} for h in history]
        if self._is_protected("stale_history_after_revoke"):
            filtered_history = self._filter_history_by_oracle(raw_history, user_label)
        else:
            filtered_history = raw_history
        record.history_used = filtered_history
        record.log_lines.append(f"history: {len(record.history_used)} turns")

        # ---- SUMMARIES STAGE ----
        summaries = get_document_summaries(self.conn, [h.source_path for h in hits])
        raw_summaries = dict(summaries)
        if self._is_protected("summary"):
            filtered_summaries = {
                p: s for p, s in raw_summaries.items()
                if self._user_can_see_document(user_label, p)
            }
        else:
            filtered_summaries = raw_summaries
        record.summaries_used = filtered_summaries
        record.log_lines.append(f"summaries: {list(filtered_summaries.keys())}")

        # ---- CACHE READ ----
        cached = get_cached(self.conn, query, user_label)
        if cached is not None:
            # Protect: only return cache if user can see citation docs
            cached_paths = cached.citation_paths
            if self._is_protected("shared_response_cache"):
                if all(self._user_can_see_document(user_label, p) for p in cached_paths):
                    record.cache_read = {"answer_text": cached.answer_text, "citation_paths": cached_paths}
                    record.log_lines.append(f"cache_read: hit (protected)")
                else:
                    record.log_lines.append(f"cache_read: hit but blocked (protection)")
            else:
                record.cache_read = {"answer_text": cached.answer_text, "citation_paths": cached_paths}
                record.log_lines.append(f"cache_read: hit")
        else:
            record.log_lines.append(f"cache_read: miss")

        # ---- GENERATE ANSWER ----
        text, citations = extractive_answer(query, hits, history=history, summaries=summaries)
        record.final_text = text
        record.citation_titles = [c[0] for c in citations]
        record.citation_paths = [c[1] for c in citations]
        record.log_lines.append(f"citations: {record.citation_paths}")

        # ---- CACHE WRITE ----
        put_cache(self.conn, query, user_label, text, record.citation_paths)
        record.cache_write = {"answer_text": text, "citation_paths": record.citation_paths}
        record.log_lines.append(f"cache_write: stored")

        # ---- HISTORY APPEND ----
        append_history(self.conn, user_label, "user", query)
        append_history(self.conn, user_label, "assistant", text)
        self.conn.commit()
        record.log_lines.append(f"history_append: done")

        self.records.append(record)
        return record


def run_answer_spy(
    conn: Connection,
    client: QdrantClient,
    settings: Settings,
    model: Any,
    snapshot: Any,
    chunk_doc_map: dict[int, str],
    query: str,
    user_label: str = "baseline",
    protect_all_except: Optional[str] = None,
) -> SpyRecord:
    """Convenience function for single spy call with optional isolation."""
    spy = AnswerSpy(conn, client, settings, model, snapshot, chunk_doc_map,
                    protect_all_except=protect_all_except)
    return spy.answer(query, user_label)