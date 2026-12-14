"""fastembed wrapper. The model is local ONNX, not PyTorch, because the disk is nearly full."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from awareness.chunking import Tokenizer
from awareness.config import Settings


def _prepare_env(settings: Settings) -> None:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    # Keep the M1's 8 GB for Postgres and Qdrant as well as this process.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(settings.model_dir))


class _FastembedTokenizer:
    def __init__(self, tokenizer: object) -> None:
        self._tokenizer = tokenizer

    def encode_spans(self, text: str) -> list[tuple[int, int]]:
        try:
            encoded = self._tokenizer.encode(text, add_special_tokens=False)  # type: ignore[call-arg]
        except TypeError:
            encoded = self._tokenizer.encode(text)  # type: ignore[call-arg]
        offsets = getattr(encoded, "offsets", None)
        if not offsets:
            raise RuntimeError("Tokenizer did not return character offsets. Refusing to decode tokens into chunk text.")
        spans: list[tuple[int, int]] = []
        for start, end in offsets:
            if end > start:
                spans.append((int(start), int(end)))
        return spans


def _find_tokenizer(model: object) -> object:
    candidates = [
        getattr(model, "tokenizer", None),
        getattr(getattr(model, "model", None), "tokenizer", None),
    ]
    embedding = getattr(model, "embedding", None)
    if embedding is not None:
        candidates.append(getattr(embedding, "tokenizer", None))
        candidates.append(getattr(getattr(embedding, "model", None), "tokenizer", None))
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "encode") and hasattr(candidate, "decode"):
            return candidate
    raise RuntimeError(
        "The embedding model did not expose a tokenizer. "
        "Refusing to guess token counts, because a wrong guess truncates chunks."
    )


@lru_cache(maxsize=1)
def load_model(settings_root: str | None = None):
    settings = Settings() if settings_root is None else Settings()
    _prepare_env(settings)
    from fastembed import TextEmbedding

    # CPU only. CoreML compilation would spend disk and RAM this machine does not have.
    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=str(settings.model_dir),
        threads=2,
        providers=["CPUExecutionProvider"],
    )


def tokenizer_for(model: object) -> Tokenizer:
    return _FastembedTokenizer(_find_tokenizer(model))


def _unit(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if norm < 1e-12:
        raise RuntimeError("embedding norm is zero")
    return array / np.float32(norm)


def embed_passages(model: object, texts: list[str]) -> np.ndarray:
    rows = [_unit(vector) for vector in model.embed(texts)]  # type: ignore[attr-defined]
    if not rows:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(rows)


def embed_query(model: object, query: str) -> np.ndarray:
    if not hasattr(model, "query_embed"):
        raise RuntimeError("fastembed model has no query_embed; bge queries need the query prefix")
    vector = next(iter(model.query_embed([query])))  # type: ignore[attr-defined]
    return _unit(vector)
