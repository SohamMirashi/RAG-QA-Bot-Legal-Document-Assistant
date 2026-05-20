"""
rag_engine.py — Core RAG pipeline
Handles: PDF parsing → chunking → embeddings → FAISS → retrieval → LLM answer
"""

import os
import pickle
import requests
import numpy as np
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss

# ── Config ──────────────────────────────────────────────────────────────────
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"       # fast & good enough
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 50
TOP_K            = 5
OLLAMA_URL       = "http://localhost:11434/api/generate"
OLLAMA_MODEL     = "llama3.2"                  # change to whatever you have pulled
FAISS_INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH      = "chunks.pkl"

# ── Singleton model (loaded once) ───────────────────────────────────────────
_embed_model = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


# ── PDF → Chunks ─────────────────────────────────────────────────────────────
def load_and_chunk_pdfs(pdf_paths: list[str]) -> list[str]:
    """Load PDFs and split into text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    all_chunks = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        pages  = loader.load()
        chunks = splitter.split_documents(pages)
        all_chunks.extend([c.page_content for c in chunks])
    return all_chunks


# ── Embed & Index ────────────────────────────────────────────────────────────
def build_faiss_index(chunks: list[str]):
    """Embed chunks and build FAISS index. Saves to disk."""
    model      = get_embed_model()
    embeddings = model.encode(chunks, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings, dtype="float32")

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    return index, chunks


def load_faiss_index():
    """Load saved FAISS index and chunks from disk."""
    if not Path(FAISS_INDEX_PATH).exists() or not Path(CHUNKS_PATH).exists():
        return None, []
    index  = faiss.read_index(FAISS_INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def index_exists() -> bool:
    return Path(FAISS_INDEX_PATH).exists() and Path(CHUNKS_PATH).exists()


# ── Retrieval ────────────────────────────────────────────────────────────────
def retrieve_chunks(query: str, index, chunks: list[str], top_k: int = TOP_K) -> list[str]:
    """Embed query, find top-k nearest chunks."""
    model     = get_embed_model()
    q_embed   = np.array(model.encode([query]), dtype="float32")
    _, idxs   = index.search(np.array(q_embed, dtype="float32"), top_k)
    return [chunks[i] for i in idxs[0] if i < len(chunks)]


# ── LLM via Ollama ───────────────────────────────────────────────────────────
def ask_ollama(query: str, context_chunks: list[str]) -> str:
    """Send prompt+context to Ollama and return the answer."""
    context = "\n\n---\n\n".join(context_chunks)
    prompt  = f"""You are a helpful legal document assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I couldn't find that in the provided documents."

Context:
{context}

Question: {query}

Answer:"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "No response from model.")
    except requests.exceptions.ConnectionError:
        return "❌ Could not connect to Ollama. Make sure it's running: `ollama serve`"
    except Exception as e:
        return f"❌ Error from Ollama: {e}"


# ── Full pipeline ─────────────────────────────────────────────────────────────
def process_pdfs_and_index(pdf_paths: list[str]) -> tuple[int, str]:
    """End-to-end: load PDFs, chunk, embed, index. Returns (num_chunks, status)."""
    chunks = load_and_chunk_pdfs(pdf_paths)
    if not chunks:
        return 0, "No text found in PDFs."
    build_faiss_index(chunks)
    return len(chunks), f"Indexed {len(chunks)} chunks from {len(pdf_paths)} PDF(s)."


def answer_query(query: str) -> dict:
    """Retrieve + generate. Returns dict with answer and source chunks."""
    index, chunks = load_faiss_index()
    if index is None:
        return {"answer": "⚠️ No documents indexed yet. Please upload PDFs first.", "chunks": []}
    relevant = retrieve_chunks(query, index, chunks)
    answer   = ask_ollama(query, relevant)
    return {"answer": answer, "chunks": relevant}
