"""Step 1: read PDFs and split them into chunks that remember their page."""
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str  # file name
    page: int    # 1-based position in the PDF file


def split_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping pieces, avoiding cuts in the middle of a word."""
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be at least 0 and less than half of size")
    text = " ".join(text.split())  # collapse messy PDF whitespace
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)  # begin the next piece on a whole word
        if space != -1:
            start = space + 1
    return pieces


def load_pdf(file, name: str) -> list[Chunk]:
    """`file` is a path or file-like object. Chunks never cross a page boundary,
    so every chunk has exactly one page number to cite."""
    chunks = []
    for page_number, page in enumerate(PdfReader(file).pages, start=1):
        for piece in split_text(page.extract_text() or ""):
            chunks.append(Chunk(piece, name, page_number))
    return chunks
