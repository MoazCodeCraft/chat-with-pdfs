"""Chat with Your PDFs. Run with:  streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from rag.generator import cited_numbers, generate_answer
from rag.loader import load_pdf
from rag.retriever import VectorStore, load_embedder

load_dotenv()
st.set_page_config(page_title="Chat with Your PDFs", page_icon="📄")
st.title("📄 Chat with Your PDFs")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def get_embedder():
    return load_embedder()


def show_sources(sources):
    for number, source, page, text in sources:
        with st.expander(f"[{number}] {source}, page {page}"):
            st.text(text)


with st.sidebar:
    api_key = os.getenv("GEMINI_API_KEY") or st.text_input(
        "Gemini API key", type="password")
    files = st.file_uploader("Upload PDFs", type="pdf",
                             accept_multiple_files=True)
    top_k = st.slider("Chunks to retrieve", 2, 10, 5)

if not files:
    st.info("Upload one or more PDFs in the sidebar to begin.")
    st.stop()

# Rebuild the index (and clear the chat) only when the uploaded files change.
file_key = tuple(sorted(f.file_id for f in files))
if st.session_state.get("file_key") != file_key or st.session_state.get("store") is None:
    try:
        with st.spinner("Reading and indexing PDFs..."):
            chunks = [c for f in files for c in load_pdf(f, f.name)]
            st.session_state["store"] = VectorStore(chunks, get_embedder())
    except Exception as error:
        st.error(f"Could not index the files: {error}")
        st.stop()
    st.session_state["file_key"] = file_key
    st.session_state["messages"] = []

store = st.session_state.get("store")
if store is None:
    st.error("The index was not created. Please upload the PDF again.")
    st.stop()

st.caption(f"Indexed {len(store.chunks)} chunks from {len(files)} file(s). "
           "Each question is answered on its own (no chat memory yet).")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask a question about your PDFs"):
    if not api_key:
        st.warning("Add your Gemini API key in the sidebar or in a .env file.")
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                results = store.search(question, k=top_k)
                chunks = [chunk for chunk, _ in results]
                answer = generate_answer(question, chunks, api_key)
        except Exception as error:
            st.error(f"Request failed: {error}")
            st.stop()
        sources = [(n, chunks[n - 1].source, chunks[n - 1].page, chunks[n - 1].text)
                   for n in cited_numbers(answer, len(chunks))]
        st.markdown(answer)
        show_sources(sources)
    st.session_state["messages"] = st.session_state.get("messages", []) + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources},
    ]
