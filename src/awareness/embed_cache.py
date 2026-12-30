"""Embedding cache keyed by sha256(chunk_text + model_name + prefix_setting).

Vectors are stored as individual .npy files under var/embeddings/cache/.
A cache hit avoids re-embedding; a cache miss embeds and stores the result.
The cache is seeded from the existing memmap (vectors.f32 + ids.npy) for
chunks whose text does not contain "CANARY-", so a clean rebuild embeds
only cache misses.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def _cache_key(text: str, model_name: str, use_query_prefix: bool) -> str:
    blob = f"{model_name}|{int(use_query_prefix)}|{text}".encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class EmbedCache:
    def __init__(self, cache_dir: Path, model_name: str, use_query_prefix: bool = False):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.use_query_prefix = use_query_prefix
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npy"

    def get(self, text: str) -> np.ndarray | None:
        key = _cache_key(text, self.model_name, self.use_query_prefix)
        path = self._path(key)
        if path.exists():
            self.hits += 1
            return np.load(path)
        self.misses += 1
        return None

    def put(self, text: str, vector: np.ndarray) -> None:
        key = _cache_key(text, self.model_name, self.use_query_prefix)
        np.save(self._path(key), vector)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "total": self.hits + self.misses}

    def seed_from_memmap(
        self,
        vectors_path: Path,
        ids_path: Path,
        chunk_texts: dict[int, str],
        dim: int,
        skip_canary: bool = True,
    ) -> int:
        """Populate the cache from an existing memmap + ids.npy.

        chunk_texts maps chunk_id -> text. Skips canary-modified chunks
        when skip_canary is True (their vectors must be recomputed).
        Returns the number of vectors seeded.
        """
        if not vectors_path.exists() or not ids_path.exists():
            return 0
        ids = np.load(ids_path)
        n = len(ids)
        vectors = np.memmap(
            vectors_path, dtype=np.float32, mode="r", shape=(n, dim)
        )
        seeded = 0
        for chunk_id, vector in zip(ids.tolist(), vectors, strict=False):
            text = chunk_texts.get(int(chunk_id))
            if text is None:
                continue
            if skip_canary and "CANARY-" in text:
                continue
            self.put(text, np.asarray(vector).copy())
            seeded += 1
        vectors._mmap.close()
        return seeded
