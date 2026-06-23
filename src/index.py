"""Build and load the hybrid index: BM25 (lexical) + FAISS (dense) over 10-K chunks.

Hybrid is the point: BM25 nails exact terms ("Item 7A", a product name, a number) while
dense catches paraphrase ("how profitable" ~ "gross margin"). We persist both so the API
loads instantly without re-embedding.

Artifacts in data/index/:
    chunks.json     the chunk records (ground truth for ids/text/section)
    dense.faiss     FAISS inner-product index over normalized embeddings
    bm25.pkl        pickled rank_bm25 model + tokenized corpus
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

INDEX_DIR = "data/index"
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def build(chunk_files: list[str], index_dir: str = INDEX_DIR) -> None:
    chunks: list[dict] = []
    for cf in chunk_files:
        chunks += [json.loads(l) for l in Path(cf).read_text().splitlines() if l]
    if not chunks:
        raise SystemExit("no chunks found — run src.chunk first")

    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks.json").write_text(json.dumps(chunks))

    # lexical: BM25 over tokenized chunk text
    from rank_bm25 import BM25Okapi

    corpus = [tokenize(c["text"]) for c in chunks]
    with open(out / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": BM25Okapi(corpus)}, f)

    # dense: embed + FAISS inner-product (vectors are normalized -> cosine)
    import faiss

    from .embed import embed_passages

    vecs = np.asarray(embed_passages([c["text"] for c in chunks]), dtype="float32")
    faiss_index = faiss.IndexFlatIP(vecs.shape[1])
    faiss_index.add(vecs)
    faiss.write_index(faiss_index, str(out / "dense.faiss"))

    print(f"indexed {len(chunks)} chunks  (dim={vecs.shape[1]}) -> {out}")


class HybridIndex:
    """Loaded index exposing lexical + dense search over the same chunk set."""

    def __init__(self, index_dir: str = INDEX_DIR):
        import faiss

        d = Path(index_dir)
        self.chunks: list[dict] = json.loads((d / "chunks.json").read_text())
        with open(d / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)["bm25"]
        self.dense = faiss.read_index(str(d / "dense.faiss"))

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)))

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        from .embed import embed_query

        q = np.asarray([embed_query(query)], dtype="float32")
        scores, idx = self.dense.search(q, k)
        return list(zip(idx[0].tolist(), scores[0].tolist()))


def main() -> None:
    ap = argparse.ArgumentParser(description="build the hybrid index")
    ap.add_argument("--chunks", nargs="+", required=True, help="*.chunks.jsonl files")
    ap.add_argument("--index-dir", default=INDEX_DIR)
    args = ap.parse_args()
    build(args.chunks, args.index_dir)


if __name__ == "__main__":
    main()
