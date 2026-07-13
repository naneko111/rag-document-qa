"""
app.py
Streamlit UI for the RAG Document Q&A system.

Run with:
    streamlit run app.py
"""

import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rag import RAGPipeline

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG Document Q&A")
st.markdown(
    "Upload a PDF or text document, then ask questions about its contents. "
    "Answers are grounded strictly in the document — no hallucination."
)

# ── Pipeline (cached so it survives reruns) ───────────────────────────────────
@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = get_pipeline()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False

# ── Sidebar: document upload ──────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Document")
    uploaded_file = st.file_uploader(
        "Upload a PDF or TXT file",
        type=["pdf", "txt", "md"],
    )

    if uploaded_file:
        col1, col2 = st.columns(2)

        with col1:
            if st.button("Process", use_container_width=True):
                with st.spinner("Chunking and embedding..."):
                    suffix = "." + uploaded_file.name.rsplit(".", 1)[-1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    try:
                        n_chunks = pipeline.ingest(tmp_path)
                        st.success(f"✅ {n_chunks} chunks stored")
                        st.session_state.doc_loaded = True
                        st.session_state.messages = []
                    except Exception as e:
                        st.error(f"Error: {e}")
                    finally:
                        os.unlink(tmp_path)

        with col2:
            if st.button("Clear", use_container_width=True):
                pipeline.clear()
                st.session_state.doc_loaded = False
                st.session_state.messages = []
                st.success("Cleared.")

    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. Document is split into overlapping chunks\n"
        "2. Each chunk is embedded using `all-MiniLM-L6-v2`\n"
        "3. Embeddings stored in ChromaDB\n"
        "4. Your question retrieves top-5 relevant chunks\n"
        "5. Claude generates an answer from that context"
    )

# ── Chat interface ────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Retrieved context"):
                for i, chunk in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}:**\n\n{chunk[:400]}...")

if not st.session_state.doc_loaded:
    st.info("👈 Upload and process a document to get started.")
else:
    if question := st.chat_input("Ask a question about your document..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating..."):
                result = pipeline.query(question)

            st.write(result["answer"])
            if result["sources"]:
                with st.expander("📎 Retrieved context"):
                    for i, chunk in enumerate(result["sources"], 1):
                        st.markdown(f"**Chunk {i}:**\n\n{chunk[:400]}...")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            }
        )
