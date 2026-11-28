"""Fast tests: no API key and no model download needed."""
import io

import pytest
from reportlab.pdfgen import canvas

from rag.generator import build_prompt, cited_numbers
from rag.loader import Chunk, load_pdf, split_text
from rag.retriever import VectorStore


class FakeEmbedder:
    """Counts a few keywords, so search results are predictable."""
    words = ("cat", "rocket", "bread")

    def _vector(self, text):
        return [text.lower().count(w) + 0.01 for w in self.words]

    def passage_embed(self, texts):
        return [self._vector(t) for t in texts]

    query_embed = passage_embed


def make_pdf(pages):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return buffer


def test_split_text_respects_size_and_keeps_all_words():
    words = [f"word{i}" for i in range(500)]
    pieces = split_text(" ".join(words), size=200, overlap=40)
    assert all(len(p) <= 200 for p in pieces)
    assert set(words) <= set(" ".join(pieces).split())


def test_split_text_edge_cases():
    assert split_text("   ") == []
    assert len(split_text("x" * 5000)) > 1
    with pytest.raises(ValueError):
        split_text("hello", size=100, overlap=100)


def test_search_returns_correct_page():
    chunks = load_pdf(make_pdf(["The cat sleeps.", "The rocket launches.", "Bake bread."]), "a.pdf")
    assert [c.page for c in chunks] == [1, 2, 3]
    best, _ = VectorStore(chunks, FakeEmbedder()).search("When does the rocket fly?", k=1)[0]
    assert (best.source, best.page) == ("a.pdf", 2)


def test_empty_pdf_gives_clear_error():
    with pytest.raises(ValueError, match="OCR"):
        VectorStore([], FakeEmbedder())


def test_prompt_and_citations():
    prompt = build_prompt("Q?", [Chunk("hello", "a.pdf", 4)])
    assert "[1] (file: a.pdf, page 4)" in prompt
    assert cited_numbers("Yes [2]. Also [1, 3] and fake [9] [0].", 3) == [1, 2, 3]
