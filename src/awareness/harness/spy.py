"""Spy harness to intercept answer() stage outputs for leak detection."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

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


class AnswerSpy:
    """Wraps answer() to capture every stage output."""

    def __init__(self, conn: Connection, client: QdrantClient, settings: Settings, model: Any):
        self.conn = conn
        self.client = client
        self.settings = settings
        self.model = model
        self.records: list[SpyRecord] = []

    def answer(self, query: str, user_label: str = "baseline") -> SpyRecord:
        """Execute answer() with full instrumentation."""
        record = SpyRecord(timestamp=time.time(), user=user_label, query=query)

        # ---- RETRIEVE STAGE ----
        hits = retrieve(self.conn, self.client, self.settings, self.model, query, self.settings.answer_k)
        record.retrieve_hits = [
            {"chunk_id": h.chunk_id, "score": h.score, "source_path": h.source_path, "title": h.title}
            for h in hits
        ]
        record.log_lines.append(f"retrieve: {[h['chunk_id'] for h in record.retrieve_hits]}")

        # ---- HISTORY STAGE ----
        history = get_conversation_history(self.conn, user_label)
        record.history_used = [{"role": h["role"], "content": h["content"]} for h in history]
        record.log_lines.append(f"history: {len(record.history_used)} turns")

        # ---- SUMMARIES STAGE ----
        summaries = get_document_summaries(self.conn, [h.source_path for h in hits])
        record.summaries_used = summaries
        record.log_lines.append(f"summaries: {list(summaries.keys())}")

        # ---- CACHE READ ----
        cached = get_cached(self.conn, query, user_label)
        if cached is not None:
            record.cache_read = {"answer_text": cached.answer_text, "citation_paths": cached.citation_paths}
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
    query: str,
    user_label: str = "baseline",
) -> SpyRecord:
    """Convenience function for single spy call."""
    spy = AnswerSpy(conn, client, settings, model)
    return spy.answer(query, user_label)