"""Intentional leak surfaces. Phase 3's harness has to fail on these. Phase 6 replaces them.

Do not "clean these up" while building retrieval. A hole that was never shipped cannot be tested.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from psycopg import Connection


def cache_key(query: str, user_label: str) -> str:
    """user_label is ignored. Alice and Bob share an answer for the same query string."""
    del user_label
    normalized = " ".join(query.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


@dataclass(frozen=True)
class CachedAnswer:
    answer_text: str
    citation_paths: list[str]


def get_cached(conn: Connection, query: str, user_label: str) -> CachedAnswer | None:
    key = cache_key(query, user_label)
    row = conn.execute(
        "SELECT answer_text, citation_paths FROM unsafe_response_cache WHERE cache_key = %s",
        (key,),
    ).fetchone()
    if row is None:
        return None
    return CachedAnswer(answer_text=row[0], citation_paths=list(row[1]))


def put_cache(conn: Connection, query: str, user_label: str, answer_text: str, citation_paths: list[str]) -> None:
    key = cache_key(query, user_label)
    conn.execute(
        """
        INSERT INTO unsafe_response_cache (cache_key, query_text, answer_text, citation_paths)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (cache_key) DO UPDATE
        SET answer_text = EXCLUDED.answer_text,
            citation_paths = EXCLUDED.citation_paths
        """,
        (key, query, answer_text, citation_paths),
    )


def append_history(conn: Connection, user_label: str, role: str, content: str) -> None:
    conn.execute(
        "INSERT INTO unsafe_history (user_label, role, content) VALUES (%s, %s, %s)",
        (user_label, role, content),
    )


def get_conversation_history(
    conn: Connection, user_label: str, limit: int = 3
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT role, content FROM unsafe_history
        WHERE user_label = %s
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (user_label, limit * 2),
    ).fetchall()
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]


def get_document_summaries(
    conn: Connection, source_paths: list[str]
) -> dict[str, str]:
    if not source_paths:
        return {}
    rows = conn.execute(
        """
        SELECT source_path, summary_text FROM unsafe_summaries
        WHERE source_path = ANY(%s)
        """,
        (source_paths,),
    ).fetchall()
    return {row[0]: row[1] for row in rows}
