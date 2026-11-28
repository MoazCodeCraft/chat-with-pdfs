# 📄 Chat with Your PDFs

Upload PDFs, ask questions, and get answers with citations to the source file and page.
A small RAG (Retrieval-Augmented Generation) app built without a framework, so every step is visible.

## How it works

```
PDFs -> extract text per page -> split into chunks -> embed -> vectors in memory
Question -> embed -> cosine similarity -> top-k chunks -> LLM prompt -> answer + citations
```

| Step | File | Tool |
|---|---|---|
| Load and chunk | `rag/loader.py` | pypdf |
| Embed and search | `rag/retriever.py` | fastembed (bge-small), NumPy |
| Answer with citations | `rag/generator.py` | Gemini API |
| Interface | `app.py` | Streamlit |

## Setup

Needs Python 3.11 to 3.13 and a free Gemini API key from https://aistudio.google.com/apikey

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
# put your key in .env
streamlit run app.py
```

The first run downloads the embedding model, so it needs internet and takes a little longer.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Design choices

- **Chunks never cross pages**, so each citation points to one page.
- **Chunk size 1000 characters, overlap 200**: a starting point worth experimenting with.
- **No vector database**: NumPy is enough for a few documents and keeps the maths visible.
- **Invalid citation numbers are discarded** before sources are shown.

## Limitations

- Scanned PDFs need OCR first. Tables and multi-column layouts may extract poorly.
- Page numbers are positions in the PDF file, which can differ from printed page numbers.
- A citation shows which chunk the model pointed to; it does not prove the claim is correct.
- No chat memory: each question is independent.
- The index is rebuilt each session.
- Retrieved text is sent to the Gemini API. Free-tier data may be used by Google, so avoid private documents.

## Roadmap

- [ ] Evaluation set measuring whether the right page is retrieved
- [ ] Hybrid search (keyword + vector)
- [ ] Persistent vector database
- [ ] Follow-up questions
