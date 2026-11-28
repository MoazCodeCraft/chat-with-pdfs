"""Steps 2 and 3: turn chunks into vectors and find the ones closest to a question."""
import numpy as np
from fastembed import TextEmbedding

from rag.loader import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, free, runs on a normal laptop CPU


def load_embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)  # downloads the model on first use


def _normalize(vectors) -> np.ndarray:
    vectors = np.asarray(list(vectors), dtype=np.float32)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


class VectorStore:
    """A tiny in-memory vector database, written out so you can see how search works."""

    def __init__(self, chunks: list[Chunk], embedder):
        if not chunks:
            raise ValueError("No text found. Scanned (image-only) PDFs need OCR first.")
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = _normalize(embedder.passage_embed([c.text for c in chunks]))

    def search(self, question: str, k: int = 5) -> list[tuple[Chunk, float]]:
        query = _normalize(self.embedder.query_embed([question]))[0]
        scores = self.vectors @ query  # cosine similarity (vectors have length 1)
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best]
