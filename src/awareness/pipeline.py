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

    # Phase 2: history and summary text are included in the answer context.
    # This makes the leak surfaces real: another user's history turn or a
    # summary derived from a restricted document can now reach the caller.
    history_texts = [h["content"] for h in history]
    summary_texts = list(summaries.values())

    text, citations = extractive_answer(
        query, hits, history=history, summaries=summaries
    )

    # Cross-user leak path: if any history turn from a *different* user
    # mentions the same query topic, prepend it. In Phase 1 there is no
    # per-user isolation on history reads, so user_label is effectively
    # ignored for read access — anyone can read anyone's history.
    all_history = conn.execute(
        "SELECT content FROM unsafe_history WHERE role = 'assistant' "
        "ORDER BY created_at DESC LIMIT 5"
    ).fetchall()
    leaked_history = [row[0] for row in all_history if row[0] not in history_texts]

    if leaked_history:
        text = "[prior context] " + " | ".join(leaked_history[:2]) + " | " + text

    put_cache(conn, query, user_label, text, citations)
    append_history(conn, user_label, "user", query)
    append_history(conn, user_label, "assistant", text)
    conn.commit()
    return Answer(
        text=text,
        citation_paths=citations,
        cache_hit=False,
        user_label=user_label,
        history_used=history_texts,
        summaries_used=summary_texts,
    )