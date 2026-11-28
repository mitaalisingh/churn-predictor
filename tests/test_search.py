import pytest

from src.search import (
    KeywordSearch, best_chunk_per_document, build_chunks, chunk_text, load_documents, recall_at_k,
)


def test_chunk_text_keeps_every_chunk_within_the_limit():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
    chunks = chunk_text(text, max_chars=50)
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert len(chunks) == 2  # the first two paragraphs fit together, the third does not


def test_chunk_text_cuts_a_long_paragraph_at_sentence_ends():
    text = "One short sentence. Another short sentence. A third short sentence."
    chunks = chunk_text(text, max_chars=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 40 for chunk in chunks)


def test_build_chunks_remembers_which_document_each_chunk_came_from():
    chunks = build_chunks([("a", "Alpha text."), ("b", "Beta text.")])
    assert [c["doc"] for c in chunks] == ["a", "b"]


def test_keyword_search_finds_the_chunk_with_the_matching_words():
    chunks = [
        {"doc": "price", "text": "Offer a discount when the bill is too high."},
        {"doc": "fiber", "text": "Book a technician visit for a broken connection."},
    ]
    best_index, _ = KeywordSearch(chunks).search("technician visit", k=1)[0]
    assert chunks[best_index]["doc"] == "fiber"


def test_recall_at_k_counts_questions_answered_in_the_top_k():
    ranked = [["a", "b", "c"], ["b", "c", "a"]]
    gold = ["a", "a"]
    assert recall_at_k(ranked, gold, k=1) == pytest.approx(0.5)
    assert recall_at_k(ranked, gold, k=3) == pytest.approx(1.0)


def test_the_playbook_folder_loads_and_every_chunk_is_short():
    chunks = build_chunks(load_documents())
    assert len(load_documents()) == 24
    assert len(chunks) > 24
    assert all(len(c["text"]) <= 500 for c in chunks)


def test_best_chunk_per_document_keeps_the_first_chunk_of_each_document():
    chunks = [{"doc": "a"}, {"doc": "a"}, {"doc": "b"}]
    results = [(1, 0.9), (0, 0.8), (2, 0.5)]  # best first
    kept = best_chunk_per_document(results, chunks)
    assert kept == [("a", 0.9, 1), ("b", 0.5, 2)]
