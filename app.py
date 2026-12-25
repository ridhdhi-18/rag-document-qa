import os

import streamlit as st

import rag

st.set_page_config(page_title="Document Q&A")
st.title("Ask your PDFs")


@st.cache_resource
def embedder():
    return rag.load_embedder()


def saved_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


with st.sidebar:
    key = saved_key() or st.text_input("Groq API key", type="password")
    size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 0.8, 0.2, 0.05)

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if not files:
    st.info("Upload one or more PDFs to begin.")
    st.stop()

signature = (tuple(f.file_id for f in files), size)
if st.session_state.get("signature") != signature:
    with st.spinner("Reading your documents..."):
        chunks = rag.make_chunks([(f.name, f) for f in files], size)
        if not chunks:
            st.error("No text found. Scanned PDFs need OCR first.")
            st.stop()
        st.session_state.data = (rag.build_index(embedder(), chunks), chunks)
        st.session_state.signature = signature

question = st.text_input("Your question")
if question:
    if not key:
        st.error("Add your Groq API key in the sidebar.")
        st.stop()
    index, chunks = st.session_state.data
    hits = rag.search(embedder(), index, chunks, question, k)
    try:
        text, used = rag.answer(question, hits, key, min_score)
    except Exception as e:
        st.error(f"The language model request failed: {e}")
        st.stop()
    st.write(text)
    if used:
        st.subheader("Retrieved sources")
        for h in used:
            with st.expander(f"{h['file']}, page {h['page']} (score {h['score']:.2f})"):
                st.write(h["text"])
