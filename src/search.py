from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLAYBOOK_DIR = PROJECT_ROOT / "data" / "playbook"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_documents(folder=PLAYBOOK_DIR):
    """Read every .txt file in the folder. Returns a list of (document_name, text)."""
    return [(path.stem, path.read_text()) for path in sorted(Path(folder).glob("*.txt"))]


def chunk_text(text, max_chars=500):
    """Split text into chunks of at most max_chars characters.

    Paragraphs (separated by a blank line) are packed together until the next
    one would not fit. A paragraph that is too long on its own is cut at
    sentence ends.
    """
    pieces = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            current = ""
            for sentence in paragraph.split(". "):
                sentence = sentence.strip()
                if current and len(current) + len(sentence) + 2 > max_chars:
                    pieces.append(current)
                    current = sentence
                else:
                    current = f"{current}. {sentence}" if current else sentence
            pieces.append(current)

    chunks, current = [], ""
    for piece in pieces:
        if not piece:
            continue
        if current and len(current) + len(piece) + 2 > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def build_chunks(documents, max_chars=500):
    """Turn (name, text) documents into a list of {"doc": name, "text": chunk}."""
    chunks = []
    for name, text in documents:
        for chunk in chunk_text(text, max_chars):
            chunks.append({"doc": name, "text": chunk})
    return chunks


class KeywordSearch:
    """Baseline: TF-IDF word counts and cosine similarity (no neural model)."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, query, k=5):
        """Return the k best chunks as (chunk_index, score), best first."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in best]


class EmbeddingSearch:
    """Neural search: each chunk becomes a vector, closest vectors win."""

    def __init__(self, chunks, model_name=EMBEDDING_MODEL):
        # Imported here so the rest of the project works without sentence-transformers.
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        # normalize_embeddings=True makes every vector length 1, so a plain
        # dot product between two vectors equals their cosine similarity.
        self.vectors = self.model.encode([c["text"] for c in chunks], normalize_embeddings=True)

    def search(self, query, k=5):
        """Return the k best chunks as (chunk_index, score), best first."""
        query_vector = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.vectors @ query_vector
        best = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in best]


class Reranker:
    """Second pass: a cross-encoder reads the question and a chunk together
    and gives a more careful relevance score than the first search."""

    def __init__(self, chunks, model_name=RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.chunks = chunks
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, k=5):
        """candidates is a list of (chunk_index, score) from a first search."""
        pairs = [(query, self.chunks[i]["text"]) for i, _ in candidates]
        scores = self.model.predict(pairs)
        order = scores.argsort()[::-1][:k]
        return [(candidates[int(j)][0], float(scores[j])) for j in order]


def recall_at_k(ranked_docs, gold_docs, k):
    """Share of questions whose correct document is among the top k results.

    ranked_docs: for each question, the document names of the results, best first.
    gold_docs: for each question, the name of the document that has the answer.
    """
    hits = sum(gold in ranked[:k] for ranked, gold in zip(ranked_docs, gold_docs))
    return hits / len(gold_docs)


def best_chunk_per_document(results, chunks):
    """Keep only the best chunk of each document.

    results: (chunk_index, score) pairs, best first.
    Returns (document_name, score, chunk_index) tuples, best first, one per document.
    """
    seen = set()
    best = []
    for chunk_index, score in results:
        doc = chunks[chunk_index]["doc"]
        if doc not in seen:
            seen.add(doc)
            best.append((doc, score, chunk_index))
    return best
