"""Embedding model wrapper. Lazy-loads a small open BGE model (CPU-friendly, free).

Centralized so the index and the query path use identical vectors. Model id is
overridable via the EMBED_MODEL env var.
"""
from __future__ import annotations

import os

_DEFAULT = "BAAI/bge-small-en-v1.5"
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(os.getenv("EMBED_MODEL", _DEFAULT))
    return _model


def embed_passages(texts: list[str]):
    """Embed corpus passages (normalized for cosine/inner-product search)."""
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def embed_query(text: str):
    """BGE recommends a retrieval instruction prefix on the query side."""
    q = "Represent this sentence for searching relevant passages: " + text
    return get_model().encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
