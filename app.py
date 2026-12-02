"""Chat with Your PDFs. Run with:  streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from rag.generator import cited_numbers, generate_answer
from rag.loader import load_pdf
from rag.retriever import VectorStore, load_embedder

load_dotenv()
st.set_page_config(page_title="Chat with Your PDFs", page_icon="📄")
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --page-bg: #09090c;
        --surface: #121218;
        --surface-raised: #191820;
        --border: #2b2933;
        --text: #f5f3f8;
        --muted: #aaa5b3;
        --magenta: #e649a8;
        --magenta-bright: #fa70bf;
    }

    .stApp,
    [data-testid="stAppViewContainer"] {
        background: var(--page-bg);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(9, 9, 12, 0.88);
    }

    [data-testid="stSidebar"] {
        background: #101015;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: transparent;
    }

    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--text);
    }

    .app-hero {
        padding: 1.15rem 0 1.6rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1.5rem;
    }

    .app-eyebrow {
        margin: 0 0 0.55rem;
        color: var(--magenta-bright);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .app-title {
        margin: 0;
        color: var(--text);
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.12;
    }

    .app-title-accent {
        color: var(--magenta-bright);
    }

    .app-subtitle {
        margin: 0.7rem 0 0;
        color: var(--muted);
        font-size: 1rem;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--muted);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stChatInput"] textarea,
    [data-baseweb="select"] > div {
        background: var(--surface-raised);
        border-color: var(--border);
        color: var(--text);
    }

    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #85808e;
    }

    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus,
    [data-testid="stChatInput"] textarea:focus {
        border-color: var(--magenta);
        box-shadow: 0 0 0 1px var(--magenta);
    }

    [data-testid="stFileUploader"] section {
        background: var(--surface);
        border: 1px dashed #514052;
        border-radius: 0.8rem;
    }

    [data-testid="stFileUploader"] button,
    [data-testid="stDownloadButton"] button {
        background: #29202b;
        border: 1px solid #65405f;
        color: var(--text);
    }

    [data-testid="stSlider"] [role="slider"] {
        background: var(--magenta);
        border-color: var(--magenta);
    }

    [data-testid="stSlider"] [data-testid="stTickBar"] {
        color: var(--muted);
    }

    [data-testid="stButton"] button,
    [data-testid="stFormSubmitButton"] button {
        background: var(--magenta);
        border: 1px solid var(--magenta);
        color: #fff;
        font-weight: 650;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        background: #c9348f;
        border-color: #c9348f;
        color: #fff;
    }

    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 0.75rem;
    }

    [data-testid="stChatMessage"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 0.85rem;
    }

    [data-testid="stAlert"] {
        background: var(--surface);
        border-color: #514052;
        color: var(--text);
    }

    [data-testid="stAlert"] > div {
        background: var(--surface);
        color: var(--text);
    }

    [data-testid="stAlert"] p {
        color: var(--text);
    }

    hr {
        border-color: var(--border);
    }

    </style>
    <header class="app-hero">
        <p class="app-eyebrow">AI document workspace</p>
        <h1 class="app-title">Chat with Your <span class="app-title-accent">PDFs</span></h1>
        <p class="app-subtitle">Ask questions and get answers grounded in your documents.</p>
    </header>
    """,
    unsafe_allow_html=True,
)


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
