"""Unit tests for the key-free parts: chunking, RRF fusion, sample ingest, section parsing."""
from src.chunk import chunk_words
from src.ingest import segment_items
from src.retrieve import _rrf


def test_chunk_overlap_and_coverage():
    words = " ".join(str(i) for i in range(500))
    chunks = chunk_words(words, size=100, overlap=20)
    assert len(chunks) >= 5
    # consecutive chunks overlap -> last 20 words of chunk0 reappear at start of chunk1
    c0_tail = chunks[0].split()[-20:]
    c1_head = chunks[1].split()[:20]
    assert c0_tail == c1_head


def test_chunk_short_text_single_chunk():
    assert chunk_words("a b c", size=100) == ["a b c"]
    assert chunk_words("", size=100) == []


def test_rrf_rewards_agreement():
    # idx 2 ranked high by both lists -> should win the fusion
    fused = _rrf([[2, 0, 1], [2, 1, 0]])
    assert max(fused, key=fused.get) == 2


def test_segment_items_splits_on_headings():
    text = (
        "Item 1. Business " + "alpha " * 60
        + "Item 1A. Risk Factors " + "beta " * 60
        + "Item 7. Management Discussion " + "gamma " * 60
    )
    secs = segment_items(text)
    sections = {s["section"] for s in secs}
    assert {"Item 1", "Item 1A", "Item 7"} <= sections
