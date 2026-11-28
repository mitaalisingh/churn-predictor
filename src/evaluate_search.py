"""Compare the three search methods with recall@k.

    python -m src.evaluate_search          tune on the dev questions only
    python -m src.evaluate_search --test   also score the test questions, once,
                                           using the settings chosen on dev
"""
import sys

import pandas as pd

from src.data import PROJECT_ROOT
from src.search import (
    EmbeddingSearch, KeywordSearch, Reranker,
    best_chunk_per_document, build_chunks, load_documents, recall_at_k,
)

CHUNK_SIZES = [300, 500, 800]   # characters per chunk, tried on dev
POOL_SIZES = [10, 20, 40]       # chunks the reranker looks at, tried on dev
K_VALUES = (1, 3, 5)


def ranked_documents(results, chunks):
    """Chunk results -> document names, one per document (its best chunk)."""
    return [doc for doc, _, _ in best_chunk_per_document(results, chunks)]


def score(searcher, questions, chunks):
    """recall@1, @3 and @5 for one search function on a set of questions."""
    ranked = [ranked_documents(searcher(q), chunks) for q in questions["question"]]
    gold = questions["document"].tolist()
    return {f"recall@{k}": recall_at_k(ranked, gold, k) for k in K_VALUES}


def build_methods(chunks):
    """Return {name: (pool_size, search_function)} for one chunk size."""
    keyword = KeywordSearch(chunks)
    embedding = EmbeddingSearch(chunks)
    reranker = Reranker(chunks)
    n = len(chunks)

    methods = {
        "keyword (TF-IDF)": (None, lambda q: keyword.search(q, n)),
        "embeddings": (None, lambda q: embedding.search(q, n)),
    }
    for pool in POOL_SIZES:
        methods[f"embeddings + reranker (pool {pool})"] = (
            pool, lambda q, pool=pool: reranker.rerank(q, embedding.search(q, pool), pool)
        )
    return methods


def family(name):
    return "embeddings + reranker" if "reranker" in name else name


def main(run_test):
    documents = load_documents()
    questions = pd.read_csv(PROJECT_ROOT / "data" / "playbook_questions.csv")
    dev = questions[questions["split"] == "dev"]
    test = questions[questions["split"] == "test"]
    n_docs = len(documents)
    print(f"documents: {n_docs} | dev questions: {len(dev)} | test questions: {len(test)}")
    print("chance level (a random ranking of the documents): "
          + ", ".join(f"recall@{k} = {k}/{n_docs} = {k / n_docs:.3f}" for k in K_VALUES))

    # Step 1: try every setting on the DEV questions only.
    rows = []
    for size in CHUNK_SIZES:
        chunks = build_chunks(documents, size)
        for name, (_, searcher) in build_methods(chunks).items():
            rows.append({"method": name, "chunk_size": size, "chunks": len(chunks),
                         **score(searcher, dev, chunks)})
    grid = pd.DataFrame(rows)
    print(f"\nDEV results (n = {len(dev)} questions each):")
    print(grid.round(3).to_string(index=False))

    # Step 2: for each method, pick the best settings on dev:
    # highest recall@1, then recall@3, then recall@5, then the larger chunk size.
    grid["family"] = grid["method"].map(family)
    ordered = grid.sort_values(["recall@1", "recall@3", "recall@5", "chunk_size"], ascending=False)
    chosen = ordered.groupby("family", sort=False).head(1).sort_values("family")
    print("\nSettings chosen on dev:")
    print(chosen[["method", "chunk_size", "recall@1", "recall@3", "recall@5"]].round(3).to_string(index=False))

    if not run_test:
        print("\n(test questions not touched; run with --test to score them once)")
        return

    # Step 3: score the TEST questions once with those settings.
    test_rows = []
    for _, choice in chosen.iterrows():
        chunks = build_chunks(documents, int(choice["chunk_size"]))
        searcher = build_methods(chunks)[choice["method"]][1]
        test_rows.append({"method": choice["method"], "chunk_size": int(choice["chunk_size"]),
                          "n_questions": len(test), **score(searcher, test, chunks)})
    result = pd.DataFrame(test_rows)
    chance = {"method": "chance level", "chunk_size": "-", "n_questions": "-",
              **{f"recall@{k}": k / n_docs for k in K_VALUES}}
    result = pd.concat([result, pd.DataFrame([chance])], ignore_index=True)
    print(f"\nTEST results (scored once, {n_docs} documents):")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(run_test="--test" in sys.argv)
