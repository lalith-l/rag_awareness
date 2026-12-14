"""Exact cosine ranking over the vectors we stored. This is the retrieval oracle for Phase 1."""

from __future__ import annotations

import numpy as np


def top_k_ids(vectors: np.ndarray, ids: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    if len(ids) == 0:
        return []
    if vectors.shape[0] != ids.shape[0]:
        raise ValueError("vectors and ids have different lengths")
    scores = vectors @ query.astype(np.float32, copy=False)
    # Lower chunk id wins a tie so the order does not depend on memmap layout.
    order = np.lexsort((ids, -scores))
    take = order[: min(k, len(order))]
    return [int(ids[i]) for i in take]


def set_recall(retrieved: list[int], reference: list[int]) -> float:
    if not reference:
        return 0.0
    return len(set(retrieved) & set(reference)) / len(reference)
