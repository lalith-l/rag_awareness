"""Write the same normalized vectors to a memmap (the oracle) and to Qdrant (the index).

Supports resume: on a fresh run the memmap is preallocated and Qdrant is recreated.
On resume, the existing memmap is opened in r+ mode, Qdrant is not recreated, and
embedding continues from the last saved offset. Each batch is flushed to the memmap,
ids.npy, and Qdrant before the progress marker is written.
"""

from __future__ import annotations

import json
import time

import numpy as np
from psycopg import Connection
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from awareness.config import Settings
from awareness.db import get_meta_int, set_meta
from awareness.embeddings import embed_passages
from awareness.embed_cache import EmbedCache


def qdrant_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def recreate_collection(client: QdrantClient, settings: Settings) -> None:
    if client.collection_exists(settings.collection):
        client.delete_collection(settings.collection)
    client.create_collection(
        collection_name=settings.collection,
        vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
    )


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    if not client.collection_exists(settings.collection):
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
    meta_path = settings.embedding_dir / "meta.json"
    cache_dir = settings.embedding_dir / "cache"

    # Embedding cache: sha256(text + model + prefix) -> vector
    cache = EmbedCache(cache_dir, settings.embedding_model, use_query_prefix=False)

    # Seed cache from existing memmap for non-CANARY chunks (avoids re-embed)
    chunk_texts: dict[int, str] = {}
    seeded = 0
    if vectors_path.exists() and ids_path.exists():
        all_rows_for_seed = conn.execute(
            "SELECT c.id, c.text FROM chunks AS c ORDER BY c.id"
        ).fetchall()
        chunk_texts = {int(r[0]): r[1] for r in all_rows_for_seed}
        seeded = cache.seed_from_memmap(
            vectors_path, ids_path, chunk_texts,
            dim=settings.embedding_dim, skip_canary=True,
        )
    print(f"embed cache seeded={seeded}", flush=True)

    # Load progress
    index_chunks_done = get_meta_int(conn, "index_chunks_done") or 0

    fresh = not vectors_path.exists() or index_chunks_done == 0

    if fresh:
        # Preallocate memmap only after ingest completes (chunk count is known)
        vectors = np.memmap(
            vectors_path,
            dtype=np.float32,
            mode="w+",
            shape=(count, settings.embedding_dim),
        )
        ids = np.empty(count, dtype=np.int64)
        recreate_collection(client, settings)
        start_offset = 0
    else:
        # Resume: open existing memmap in r+ mode
        existing_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        existing_count = existing_meta.get("count", count)
        vectors = np.memmap(
            vectors_path,
            dtype=np.float32,
            mode="r+",
            shape=(existing_count, settings.embedding_dim),
        )
        ids = np.load(ids_path)
        ensure_collection(client, settings)
        start_offset = index_chunks_done

    written = start_offset
    started = time.perf_counter()
    batch_ids: list[int] = []
    batch_texts: list[str] = []
    batch_payloads: list[dict] = []

    def flush() -> None:
        nonlocal written
        if not batch_texts:
            return
        # Check cache for each text; embed only misses
        rows: list[np.ndarray] = [None] * len(batch_texts)  # type: ignore[list-item]
        miss_indices: list[int] = []
        for i, text in enumerate(batch_texts):
            cached = cache.get(text)
            if cached is not None:
                rows[i] = cached
            else:
                miss_indices.append(i)

        if miss_indices:
            miss_texts = [batch_texts[i] for i in miss_indices]
            embedded_miss = embed_passages(model, miss_texts)
            for idx, vec in zip(miss_indices, embedded_miss, strict=True):
                rows[idx] = vec
                cache.put(batch_texts[idx], vec)

        embedded = np.vstack(rows)  # type: ignore[arg-type]
        if embedded.shape[1] != settings.embedding_dim:
            raise SystemExit(
                f"Model returned dimension {embedded.shape[1]}, pins say {settings.embedding_dim}"
            )
        # Order: flush memmap, ids.npy, Qdrant first, then write progress marker
        for row, chunk_id, payload in zip(embedded, batch_ids, batch_payloads, strict=True):
            vectors[written] = row
            ids[written] = chunk_id
            written += 1
        vectors.flush()
        np.save(ids_path, ids)

        points = [
            PointStruct(id=chunk_id, vector=row.tolist(), payload=payload)
            for row, chunk_id, payload in zip(embedded, batch_ids, batch_payloads, strict=True)
        ]
        client.upsert(collection_name=settings.collection, points=points, wait=True)

        # Write progress AFTER data is durable
        set_meta(conn, "index_chunks_done", str(written))
        conn.commit()

        batch_ids.clear()
        batch_texts.clear()
        batch_payloads.clear()
        elapsed = time.perf_counter() - started
        rate = (written - start_offset) / max(elapsed, 0.001)
        print(
            f"embed {written}/{count}, {elapsed:.1f}s elapsed, {rate:.1f} chunks/s",
            flush=True,
        )

    cursor = conn.execute(
        """
        SELECT c.id, c.text, c.document_id, d.source_path, d.title
        FROM chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        ORDER BY c.id
        """
    )
    all_rows = cursor.fetchall()

    for chunk_id, text, document_id, source_path, title in all_rows[start_offset:]:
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

    # Verify Qdrant point count matches memmap count
    qdrant_count = client.count(collection_name=settings.collection).count
    if qdrant_count != count:
        raise SystemExit(f"Qdrant has {qdrant_count} points, expected {count}")

    vectors.flush()
    np.save(ids_path, ids)
    meta = {
        "count": int(count),
        "dim": settings.embedding_dim,
        "model": settings.embedding_model,
        "handbook_sha": settings.handbook_sha,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    set_meta(conn, "embedding_model", settings.embedding_model)
    set_meta(conn, "embedding_count", str(count))
    conn.commit()
    stats = cache.stats()
    print(
        f"index done vectors={count} dim={settings.embedding_dim} "
        f"cache hits={stats['hits']} misses={stats['misses']}",
        flush=True,
    )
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
