"""Section-aware chunking: split each Item section into overlapping word windows.

10-K sections are long (Risk Factors can run 20+ pages), so we window within a section
rather than across — chunks never straddle an Item boundary, which keeps citations clean
and stops MD&A text from leaking into a Risk-Factors answer.

Output: data/processed/<ticker>.chunks.jsonl — one chunk per line:
    {"id", "ticker", "section", "title", "text"}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def chunk_words(text: str, size: int = 220, overlap: int = 40) -> list[str]:
    """Sliding word-window chunks. Overlap preserves context across the cut."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        out.append(" ".join(window))
        if start + size >= len(words):
            break
    return out


def chunk_file(in_path: str, size: int, overlap: int, out_dir: str) -> Path:
    sections = [json.loads(line) for line in Path(in_path).read_text().splitlines() if line]
    ticker = sections[0]["ticker"]
    chunks = []
    for s in sections:
        for j, body in enumerate(chunk_words(s["text"], size, overlap)):
            chunks.append({
                "id": f"{ticker}:{s['section'].replace(' ', '')}:{j}",
                "ticker": ticker,
                "section": s["section"],
                "title": s["title"],
                "text": body,
            })
    out = Path(out_dir) / f"{ticker}.chunks.jsonl"
    with open(out, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"{ticker}: {len(sections)} sections -> {len(chunks)} chunks -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="chunk processed 10-K sections")
    ap.add_argument("--in", dest="in_path", required=True, help="data/processed/<T>.jsonl")
    ap.add_argument("--size", type=int, default=220, help="words per chunk")
    ap.add_argument("--overlap", type=int, default=40, help="word overlap between chunks")
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()
    chunk_file(args.in_path, args.size, args.overlap, args.out_dir)


if __name__ == "__main__":
    main()
