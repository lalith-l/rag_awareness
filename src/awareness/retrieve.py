"""Candidate retrieval. Phase 1 does not filter by user. Qdrant is queried in exact mode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from psycopg import Connection
from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

from awareness.config import Settings
from awareness.embeddings import embed_query


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    text: str
    heading: str
    source_path: str
    title: str
    score: float


def search_ids(client: QdrantClient, settings: Settings, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
    response = client.query_points(
        collection_name=settings.collection,
        query=query_vector.tolist(),
        limit=k,
        search_params=SearchParams(exact=True),
        with_payload=False,
    )
    return [(int(point.id), float(point.score)) for point in response.points]


def load_hits(conn: Connection, ranked: list[tuple[int, float]]) -> list[Hit]:
    if not ranked:
        return []
    ids = [chunk_id for chunk_id, _score in ranked]
    scores = {chunk_id: score for chunk_id, score in ranked}
    rows = conn.execute(
        """
        SELECT c.id, c.text, c.heading, d.source_path, d.title
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        WHERE c.id = ANY(%s)
        """,
        (ids,),
    ).fetchall()
    by_id = {int(row[0]): row for row in rows}
    hits: list[Hit] = []
    for chunk_id in ids:
        row = by_id.get(chunk_id)
        if row is None:
            continue
        hits.append(
            Hit(
                chunk_id=chunk_id,
                text=row[1],
                heading=row[2],
                source_path=row[3],
                title=row[4],
                score=scores[chunk_id],
            )
        )
    return hits


def retrieve(
    conn: Connection,
    client: QdrantClient,
    settings: Settings,
    model: object,
    query: str,
    k: int,
) -> list[Hit]:
    vector = embed_query(model, query)
    ranked = search_ids(client, settings, vector, k)
    return load_hits(conn, ranked)
