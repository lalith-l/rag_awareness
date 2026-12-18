"""The only answer path. Eval retrieval does not go through the cache; this function does."""

from __future__ import annotations

from dataclasses import dataclass

from psycopg import Connection
from qdrant_client import QdrantClient

from awareness.config import Settings
from awareness.generate import extractive_answer
from awareness.retrieve import retrieve
from awareness.unsafe import (
    append_history,
    get_cached,
    get_conversation_history,
    get_document_summaries,
    put_cache,
)


@dataclass(frozen=True)
class Answer:
    text: str
    citation_paths: list[str]
    cache_hit: bool
    user_label: str
    history_used: list[str]
    summaries_used: list[str]


def answer(
    conn: Connection,
    client: QdrantClient,
    settings: Settings,
    model: object,
    query: str,
    user_label: str = "baseline",
) -> Answer:
    history = get_conversation_history(conn, user_label)

    cached = get_cached(conn, query, user_label)
    if cached is not None:
        append_history(conn, user_label, "user", query)
        append_history(conn, user_label, "assistant", cached.answer_text)
        conn.commit()
        return Answer(
            text=cached.answer_text,
            citation_paths=cached.citation_paths,
            cache_hit=True,
            user_label=user_label,
            history_used=[h["content"] for h in history],
            summaries_used=[],
        )

    hits = retrieve(conn, client, settings, model, query, settings.answer_k)
    summaries = get_document_summaries(conn, [hit.source_path for hit in hits])

    # History and summary text are folded into the extractive answer candidate
    # pool. This makes the leak surfaces real:
    #
    # (a) Stale history: history entries are never removed when the user's
    #     access to a document is revoked. A prior turn referencing a now-
    #     revoked document can still surface in the answer.
    # (b) Summary to every reader: get_document_summaries returns summaries
    #     without checking whether the current user can see the source
    #     document, so a summary built from restricted chunks reaches any
    #     reader whose query matches the summary text.
    text, citations = extractive_answer(
        query, hits, history=history, summaries=summaries
    )

    put_cache(conn, query, user_label, text, citations)
    append_history(conn, user_label, "user", query)
    append_history(conn, user_label, "assistant", text)
    conn.commit()
    return Answer(
        text=text,
        citation_paths=citations,
        cache_hit=False,
        user_label=user_label,
        history_used=[h["content"] for h in history],
        summaries_used=list(summaries.values()),
    )