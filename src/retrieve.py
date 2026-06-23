"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion, then cross-encoder rerank.

The senior pipeline, staged so each stage's lift is measurable:
  1. BM25 top-N   (lexical recall)
  2. dense top-N  (semantic recall)
  3. RRF fusion   (rank-based merge — robust, no score normalization needed)
  4. cross-encoder rerank of the fused candidates  (precision — reads query+passage jointly)

`rerank=False` returns the fused list, so an ablation can isolate the reranker's effect.
"""
from __future__ import annotations

from .index import HybridIndex

_reranker = None


def _rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: sum 1/(k+rank) across each ranked list."""
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


def _get_reranker():
    global _reranker
    if _reranker is None:
        import os

        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"))
    return _reranker


def retrieve(
    index: HybridIndex,
    query: str,
    top_k: int = 5,
    candidates: int = 20,
    rerank: bool = True,
) -> list[dict]:
    """Return up to top_k chunk dicts, each with a `score` and `stage` provenance."""
    n = len(index.chunks)
    cand = min(candidates, n)

    bm25 = index.bm25_scores(query)
    bm25_rank = list(bm25.argsort()[::-1][:cand])
    dense_rank = [i for i, _ in index.dense_search(query, cand)]

    fused = _rrf([bm25_rank, dense_rank])
    fused_ids = sorted(fused, key=fused.get, reverse=True)[:cand]

    if not rerank:
        return [{**index.chunks[i], "score": fused[i], "stage": "fused"} for i in fused_ids[:top_k]]

    pairs = [(query, index.chunks[i]["text"]) for i in fused_ids]
    ce = _get_reranker().predict(pairs)
    order = sorted(range(len(fused_ids)), key=lambda j: ce[j], reverse=True)[:top_k]
    return [{**index.chunks[fused_ids[j]], "score": float(ce[j]), "stage": "reranked"} for j in order]
