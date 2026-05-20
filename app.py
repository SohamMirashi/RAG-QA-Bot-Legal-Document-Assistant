"""
app.py — Streamlit UI for the RAG Legal Doc Bot
Run:  streamlit run app.py
"""

import streamlit as st
import requests

BACKEND = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Legal RAG Bot",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ RAG Q&A Bot — Legal Document Assistant")
st.caption("Upload legal PDFs → Ask questions → Get answers powered by local LLM (Ollama)")

# ── Sidebar: Upload PDFs ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more legal PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("🔄 Index Documents", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Chunking, embedding, indexing... this may take a minute."):
                files_payload = [
                    ("files", (f.name, f.getvalue(), "application/pdf"))
                    for f in uploaded_files
                ]
                try:
                    resp = requests.post(f"{BACKEND}/upload", files=files_payload, timeout=300)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(data["status"])
                        st.info(f"Chunks indexed: **{data['num_chunks']}**")
                    else:
                        st.error(f"Backend error: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot reach backend. Start it with: `python backend.py`")

    st.divider()

    # Index status indicator
    try:
        s = requests.get(f"{BACKEND}/status", timeout=3).json()
        if s.get("indexed"):
            st.success("✅ Documents are indexed")
        else:
            st.warning("⚠️ No documents indexed yet")
    except Exception:
        st.error("⚠️ Backend offline")

    st.divider()
    st.markdown("**Tech Stack**")
    st.markdown("""
- 🔍 Embeddings: `sentence-transformers`
- 🗃️ Vector DB: `FAISS`
- 🤖 LLM: `Ollama (llama3)`
- ⚡ API: `FastAPI`
- 🖥️ UI: `Streamlit`
""")

# ── Main: Q&A ─────────────────────────────────────────────────────────────────
st.subheader("💬 Ask a Question")

# Keep chat history in session state
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input(
    "Enter your question about the uploaded documents:",
    placeholder="e.g. What are the termination clauses in the contract?",
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_btn = st.button("Ask ➤", type="primary", use_container_width=True)
with col2:
    if st.button("Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

if ask_btn and question.strip():
    with st.spinner("Retrieving relevant chunks and generating answer..."):
        try:
            resp = requests.post(
                f"{BACKEND}/query",
                json={"question": question},
                timeout=120,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state.history.append({
                    "q": question,
                    "a": data["answer"],
                    "chunks": data.get("chunks", []),
                })
            else:
                st.error(f"Backend error: {resp.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach backend.")

# ── Display chat history ──────────────────────────────────────────────────────
for item in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        st.write(item["a"])
    with st.expander("📄 Source chunks used for this answer"):
        for i, chunk in enumerate(item["chunks"], 1):
            st.markdown(f"**Chunk {i}:**")
            st.caption(chunk)
            st.divider()
