"""Grounded answer generation with Claude, with inline [n] citations to retrieved chunks.

We pass the reranked chunks as a numbered context block and instruct the model to answer
ONLY from it and cite every claim as [n]. If ANTHROPIC_API_KEY is unset, we fall back to an
extractive answer (top chunks verbatim) so the whole pipeline still runs offline — the
retrieval/eval stages don't depend on a key.

Model: claude-opus-4-8 (per the project's Claude-API guidance).
"""
from __future__ import annotations

import os

MODEL = os.getenv("ANSWER_MODEL", "claude-opus-4-8")

SYSTEM = (
    "You are a financial-filings analyst. Answer the user's question using ONLY the "
    "numbered context passages from the company's 10-K. Cite every factual claim with the "
    "passage number in square brackets, e.g. [1] or [2][3]. If the passages do not contain "
    "the answer, say so plainly — do not use outside knowledge or guess. Be concise and "
    "quantitative where the filing is."
)


def format_context(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] ({c['ticker']} {c['section']} — {c['title']}) {c['text']}")
    return "\n\n".join(lines)


def answer(question: str, chunks: list[dict], max_tokens: int = 1024) -> dict:
    """Return {answer, citations, model, grounded}. Falls back to extractive without a key."""
    context = format_context(chunks)
    sources = [{"n": i + 1, "id": c["id"], "section": c["section"], "title": c["title"]}
               for i, c in enumerate(chunks)]

    if not os.getenv("ANTHROPIC_API_KEY"):
        extractive = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks[:3]))
        return {
            "answer": "(no ANTHROPIC_API_KEY — returning top retrieved passages verbatim)\n\n" + extractive,
            "citations": sources,
            "model": "extractive-fallback",
            "grounded": True,
        }

    import anthropic

    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"}],
    )
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return {"answer": text, "citations": sources, "model": resp.model, "grounded": True}
