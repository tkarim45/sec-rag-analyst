"""End-to-end RAG: load index -> hybrid retrieve + rerank -> grounded cited answer."""
from __future__ import annotations

import argparse

from .generate import answer
from .index import HybridIndex
from .retrieve import retrieve


class RAGPipeline:
    def __init__(self, index_dir: str = "data/index", top_k: int = 5,
                 candidates: int = 20, rerank: bool = True):
        self.index = HybridIndex(index_dir)
        self.top_k = top_k
        self.candidates = candidates
        self.rerank = rerank

    def ask(self, question: str) -> dict:
        chunks = retrieve(self.index, question, self.top_k, self.candidates, self.rerank)
        result = answer(question, chunks)
        result["retrieved"] = [
            {"id": c["id"], "section": c["section"], "score": round(c["score"], 4)} for c in chunks
        ]
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="ask a question over the indexed 10-K(s)")
    ap.add_argument("question")
    ap.add_argument("--index-dir", default="data/index")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    pipe = RAGPipeline(args.index_dir, top_k=args.top_k, rerank=not args.no_rerank)
    out = pipe.ask(args.question)
    print(f"\nMODEL: {out['model']}\n")
    print(out["answer"])
    print("\nSOURCES:")
    for s in out["citations"]:
        print(f"  [{s['n']}] {s['id']} — {s['section']} {s['title']}")
    print("\nRETRIEVED:", ", ".join(f"{r['id']}({r['score']})" for r in out["retrieved"]))


if __name__ == "__main__":
    main()
