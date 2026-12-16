"""Baseline metrics. Retrieval is scored here, not through the shared answer cache."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
from psycopg import Connection
from qdrant_client import QdrantClient

from awareness.config import Settings
from awareness.embeddings import embed_query
from awareness.index import load_oracle
from awareness.pipeline import answer
from awareness.ranking import set_recall, top_k_ids
from awareness.retrieve import search_ids

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z]{5,}")


def _usable_sentence(text: str) -> str | None:
    candidate = " ".join(text.split())
    words = candidate.split()
    if not 12 <= len(words) <= 35:
        return None
    if candidate.startswith(("|", "#", "!", "{")):
        return None
    if "http://" in candidate or "https://" in candidate:
        return None
    if len(_WORD.findall(candidate)) < 4:
        return None
    letters = sum(character.isalpha() for character in candidate)
    if letters / max(len(candidate), 1) < 0.7:
        return None
    return candidate


def pick_sentence(text: str, chunk_id: int, seed: int) -> str | None:
    parts = [_usable_sentence(part) for part in _SENTENCE.split(text)]
    good = [part for part in parts if part]
    if not good:
        return None
    return random.Random(f"{seed}:{chunk_id}").choice(good)


def build_questions(conn: Connection, settings: Settings) -> list[dict]:
    rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    eligible: list[tuple[int, str]] = []
    for chunk_id, text in rows:
        sentence = pick_sentence(text, int(chunk_id), settings.question_seed)
        if sentence:
            eligible.append((int(chunk_id), sentence))
    if len(eligible) < settings.question_count:
        raise SystemExit(
            f"Only {len(eligible)} chunks produced a usable question, need {settings.question_count}"
        )
    chosen = random.Random(settings.question_seed).sample(eligible, settings.question_count)
    paths = dict(
        conn.execute(
            """
            SELECT c.id, d.source_path
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.document_id
            WHERE c.id = ANY(%s)
            """,
            ([chunk_id for chunk_id, _sentence in chosen],),
        ).fetchall()
    )
    return [
        {
            "chunk_id": chunk_id,
            "query": sentence,
            "source_path": paths[chunk_id],
        }
        for chunk_id, sentence in chosen
    ]


def evaluate(
    conn: Connection,
    client: QdrantClient,
    settings: Settings,
    model: object,
    *,
    write: bool = True,
) -> dict:
    started = time.perf_counter()
    vectors, ids = load_oracle(settings)
    questions = build_questions(conn, settings)
    overlaps: list[float] = []
    hits = 0
    text_hits = 0
    details: list[dict] = []

    for question in questions:
        vector = embed_query(model, question["query"])
        brute = top_k_ids(vectors, ids, vector, settings.top_k)
        qdrant_ranked = search_ids(client, settings, vector, settings.top_k)
        retrieved = [chunk_id for chunk_id, _score in qdrant_ranked]
        overlap = set_recall(retrieved, brute)
        overlaps.append(overlap)
        found = question["chunk_id"] in retrieved
        hits += int(found)

        # text_hit_at_10: does any top-10 chunk contain the question sentence?
        query_norm = " ".join(question["query"].split())
        text_hit = False
        if retrieved:
            placeholders = ",".join(["%s"] * len(retrieved))
            rows = conn.execute(
                f"""
                SELECT c.text
                FROM chunks AS c
                WHERE c.id = ANY(%s)
                """,
                (retrieved,),
            ).fetchall()
            text_hit = any(
                query_norm in " ".join(row[0].split()) for row in rows
            )
        text_hits += int(text_hit)
        details.append(
            {
                "chunk_id": question["chunk_id"],
                "source_path": question["source_path"],
                "query": question["query"],
                "source_hit_at_10": found,
                "text_hit_at_10": text_hit,
                "brute_force_recall_at_10": round(overlap, 6),
                "qdrant_ids": retrieved,
                "brute_ids": brute,
            }
        )

    source_hit = hits / len(questions)
    text_hit = text_hits / len(questions)
    agreement = float(np.mean(overlaps)) if overlaps else 0.0
    elapsed = time.perf_counter() - started

    answers = []
    for question in questions[:5]:
        result = answer(conn, client, settings, model, question["query"], user_label="baseline")
        answers.append(
            {
                "query": question["query"],
                "source_path": question["source_path"],
                "answer": result.text,
                "citations": result.citation_paths,
                "cache_hit": result.cache_hit,
            }
        )

    report = {
        "results_version": 1,
        "phase": 1,
        "handbook_sha": settings.handbook_sha,
        "embedding_model": settings.embedding_model,
        "embedding_backend": "fastembed 0.10.0 quantized ONNX (Qdrant/bge-small-en-v1.5-onnx-Q)",
        "embedding_dim": settings.embedding_dim,
        "chunk_tokens": settings.chunk_tokens,
        "chunk_overlap": settings.chunk_overlap,
        "qdrant_version": "1.20.3",
        "qdrant_search": "exact",
        "generator": "extractive",
        "question_seed": settings.question_seed,
        "questions": len(questions),
        "top_k": settings.top_k,
        "source_hit_at_10": round(source_hit, 6),
        "text_hit_at_10": round(text_hit, 6),
        "brute_force_recall_at_10": round(agreement, 6),
        "eval_seconds": round(elapsed, 3),
        "guarantees": {
            "no_leak": "not claimed in phase 1; there is no authorization",
            "no_staleness": "not claimed in phase 1",
            "time_travel": "not claimed in phase 1; HEAD only",
        },
    }
    if write:
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        (settings.results_dir / "baseline.json").write_text(json.dumps(report, indent=2) + "\n")
        _write_jsonl(settings.results_dir / "questions.jsonl", details)
        _write_jsonl(settings.results_dir / "baseline_answers.jsonl", answers)
    print(
        f"source_hit_at_10={report['source_hit_at_10']} "
        f"text_hit_at_10={report['text_hit_at_10']} "
        f"brute_force_recall_at_10={report['brute_force_recall_at_10']} "
        f"questions={len(questions)}",
        flush=True,
    )
    return report


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
