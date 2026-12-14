"""Write the same normalized vectors to a memmap (the oracle) and to Qdrant (the index)."""

from __future__ import annotations

import json

import numpy as np
from psycopg import Connection
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from awareness.config import Settings
from awareness.db import set_meta
from awareness.embeddings import embed_passages


def qdrant_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def recreate_collection(client: QdrantClient, settings: Settings) -> None:
    if client.collection_exists(settings.collection):
        client.delete_collection(settings.collection)
    client.create_collection(
        collection_name=settings.collection,
        vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
    )


def build_index(conn: Connection, settings: Settings, model: object, client: QdrantClient) -> int:
    count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if count == 0:
        raise SystemExit("No chunks to embed. Ingest did not write anything.")

    settings.embedding_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = settings.embedding_dir / "vectors.f32"
    ids_path = settings.embedding_dir / "ids.npy"
    vectors = np.memmap(
        vectors_path,
        dtype=np.float32,
        mode="w+",
        shape=(count, settings.embedding_dim),
    )
    ids = np.empty(count, dtype=np.int64)

    recreate_collection(client, settings)
    written = 0
    batch_ids: list[int] = []
    batch_texts: list[str] = []
    batch_payloads: list[dict] = []

    def flush() -> None:
        nonlocal written
        if not batch_texts:
            return
        embedded = embed_passages(model, batch_texts)
        if embedded.shape[1] != settings.embedding_dim:
            raise SystemExit(
                f"Model returned dimension {embedded.shape[1]}, pins say {settings.embedding_dim}"
            )
        points: list[PointStruct] = []
        for row, chunk_id, payload in zip(embedded, batch_ids, batch_payloads, strict=True):
            vectors[written] = row
            ids[written] = chunk_id
            written += 1
            points.append(PointStruct(id=chunk_id, vector=row.tolist(), payload=payload))
        client.upsert(collection_name=settings.collection, points=points, wait=True)
        batch_ids.clear()
        batch_texts.clear()
        batch_payloads.clear()
        print(f"embed {written}/{count}", flush=True)

    cursor = conn.execute(
        """
        SELECT c.id, c.text, c.document_id, d.source_path, d.title
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        ORDER BY c.id
        """
    )
    for chunk_id, text, document_id, source_path, title in cursor:
        batch_ids.append(int(chunk_id))
        batch_texts.append(text)
        batch_payloads.append(
            {
                "chunk_id": int(chunk_id),
                "document_id": int(document_id),
                "source_path": source_path,
                "title": title,
            }
        )
        if len(batch_texts) == 64:
            flush()
    flush()

    if written != count:
        raise SystemExit(f"Embedded {written} chunks, table has {count}")

    vectors.flush()
    np.save(ids_path, ids)
    meta = {
        "count": int(count),
        "dim": settings.embedding_dim,
        "model": settings.embedding_model,
        "handbook_sha": settings.handbook_sha,
    }
    (settings.embedding_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    set_meta(conn, "embedding_model", settings.embedding_model)
    set_meta(conn, "embedding_count", str(count))
    conn.commit()
    print(f"index done vectors={count} dim={settings.embedding_dim}", flush=True)
    return int(count)


def load_oracle(settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    meta_path = settings.embedding_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit("No embedding matrix. Run `make repro` first.")
    meta = json.loads(meta_path.read_text())
    if meta["model"] != settings.embedding_model or meta["handbook_sha"] != settings.handbook_sha:
        raise SystemExit(
            "Embedding matrix was built for a different model or handbook SHA. Run `make repro`."
        )
    vectors = np.memmap(
        settings.embedding_dir / "vectors.f32",
        dtype=np.float32,
        mode="r",
        shape=(meta["count"], meta["dim"]),
    )
    ids = np.load(settings.embedding_dir / "ids.npy")
    return vectors, ids
