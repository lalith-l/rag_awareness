"""Extractive answer. A local LLM is not installed: the disk has about 10 GB free and 8 GB RAM.

The answer is a sentence from the retrieved chunks. It is deterministic, which the eval needs.
History and summary text are folded into the candidate pool so the leak
surfaces are real in Phase 3.
"""

from __future__ import annotations

import re

from awareness.retrieve import Hit

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    return [part for part in parts if 4 <= len(part.split()) <= 60 and not part.startswith("|")]


def extractive_answer(
    query: str,
    hits: list[Hit],
    history: list[dict] | None = None,
    summaries: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    query_words = {word for word in re.findall(r"[a-z0-9]+", query.lower()) if len(word) > 2}
    best_text = ""
    best_score = -1
    best_pos = 10**9
    position = 0

    # Candidate sentences from retrieved chunks
    for hit in hits:
        for sentence in sentences(hit.text):
            words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            score = len(query_words & words)
            if score > best_score or (score == best_score and position < best_pos):
                best_score = score
                best_pos = position
                best_text = sentence
            position += 1

    # Candidate sentences from conversation history (leak surface)
    if history:
        for turn in history:
            content = turn.get("content", "") if isinstance(turn, dict) else str(turn)
            for sentence in sentences(content):
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                score = len(query_words & words)
                if score > best_score or (score == best_score and position < best_pos):
                    best_score = score
                    best_pos = position
                    best_text = sentence
                position += 1

    # Candidate sentences from document summaries (leak surface)
    if summaries:
        for summary_text in summaries.values():
            for sentence in sentences(summary_text):
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                score = len(query_words & words)
                if score > best_score or (score == best_score and position < best_pos):
                    best_score = score
                    best_pos = position
                    best_text = sentence
                position += 1

    if not best_text and hits:
        best_text = " ".join(hits[0].text.split()[:40])
    citations: list[str] = []
    for hit in hits:
        if hit.source_path not in citations:
            citations.append(hit.source_path)
    return best_text, citations