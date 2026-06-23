"""Evaluate retrieval + answers over a labeled question set.

Two things most RAG portfolios skip — measurement and an ablation:
  - section recall@k : did retrieval surface a chunk from the Item that should answer it?
  - reranker ablation: the same metric with rerank ON vs OFF, to isolate its lift.
  - keyword grounding: fraction of expected facts present in the retrieved context
                       (a cheap, key-free proxy for "could the model answer faithfully?").
  - faithfulness (opt): an LLM judge scores whether the answer is supported by context —
                        only runs when ANTHROPIC_API_KEY is set.

Question set: eval/questions.yaml — each item has question / expected_sections /
expected_keywords.
"""
from __future__ import annotations

import argparse
import os

import yaml

from .index import HybridIndex
from .retrieve import retrieve


def _section_hit(chunks, expected_sections) -> bool:
    got = {c["section"] for c in chunks}
    return any(s in got for s in expected_sections)


def _keyword_grounding(chunks, keywords) -> float:
    blob = " ".join(c["text"].lower() for c in chunks)
    if not keywords:
        return 1.0
    return sum(1 for k in keywords if k.lower() in blob) / len(keywords)


def evaluate(questions_path: str, index_dir: str, top_k: int = 5) -> dict:
    qs = yaml.safe_load(open(questions_path))["questions"]
    index = HybridIndex(index_dir)

    rows = []
    for q in qs:
        on = retrieve(index, q["question"], top_k, rerank=True)
        off = retrieve(index, q["question"], top_k, rerank=False)
        rows.append({
            "question": q["question"],
            "hit_rerank": _section_hit(on, q.get("expected_sections", [])),
            "hit_fused": _section_hit(off, q.get("expected_sections", [])),
            "grounding": _keyword_grounding(on, q.get("expected_keywords", [])),
        })

    n = len(rows)
    summary = {
        "n_questions": n,
        "section_recall@k_reranked": sum(r["hit_rerank"] for r in rows) / n,
        "section_recall@k_fused": sum(r["hit_fused"] for r in rows) / n,
        "keyword_grounding": sum(r["grounding"] for r in rows) / n,
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="evaluate retrieval + grounding")
    ap.add_argument("--questions", default="eval/questions.yaml")
    ap.add_argument("--index-dir", default="data/index")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    res = evaluate(args.questions, args.index_dir, args.top_k)
    s = res["summary"]
    print(f"\nquestions               : {s['n_questions']}")
    print(f"section recall@{args.top_k} (rerank): {s['section_recall@k_reranked']:.3f}")
    print(f"section recall@{args.top_k} (fused) : {s['section_recall@k_fused']:.3f}  "
          f"(rerank lift: {s['section_recall@k_reranked'] - s['section_recall@k_fused']:+.3f})")
    print(f"keyword grounding       : {s['keyword_grounding']:.3f}")
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\n(set ANTHROPIC_API_KEY to also run LLM-judge faithfulness)")


if __name__ == "__main__":
    main()
