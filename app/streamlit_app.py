"""Streamlit UI: ask a question, see the cited answer + the retrieved passages it cites."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.pipeline import RAGPipeline

st.set_page_config(page_title="SEC 10-K RAG Analyst", layout="wide")
st.title("📚 SEC 10-K RAG Analyst")
st.caption("Grounded, cited answers over 10-K filings — hybrid retrieval + reranking.")

INDEX_DIR = "data/index"


@st.cache_resource
def load_pipe():
    if not Path(INDEX_DIR, "chunks.json").exists():
        return None
    return RAGPipeline(INDEX_DIR)


pipe = load_pipe()
if pipe is None:
    st.warning("No index found. Build one:\n\n"
               "`python -m src.ingest --sample && python -m src.chunk --in data/processed/SAMPLE.jsonl "
               "&& python -m src.index --chunks data/processed/SAMPLE.chunks.jsonl`")
    st.stop()

col_q, col_opt = st.columns([3, 1])
question = col_q.text_input("Question", "What are the company's main risk factors?")
top_k = col_opt.slider("top-k passages", 1, 10, 5)
rerank = col_opt.toggle("cross-encoder rerank", value=True)

if st.button("Ask", type="primary") and question:
    pipe.top_k, pipe.rerank = top_k, rerank
    with st.spinner("retrieving + answering…"):
        out = pipe.ask(question)

    st.subheader("Answer")
    st.caption(f"model: `{out['model']}`")
    st.markdown(out["answer"])

    st.subheader("Cited passages")
    by_id = {r["id"]: r for r in out["retrieved"]}
    for s in out["citations"]:
        r = by_id.get(s["id"], {})
        with st.expander(f"[{s['n']}] {s['id']} — {s['section']} {s['title']}  (score {r.get('score', '?')})"):
            chunk = next((c for c in pipe.index.chunks if c["id"] == s["id"]), None)
            st.write(chunk["text"] if chunk else "(text unavailable)")
