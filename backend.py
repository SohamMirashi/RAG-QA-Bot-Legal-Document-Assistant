"""
backend.py — FastAPI server
Exposes two endpoints:
  POST /upload   → accepts PDFs, indexes them
  POST /query    → accepts a question, returns answer + context chunks
"""

import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from rag_engine import process_pdfs_and_index, answer_query, index_exists

app = FastAPI(title="RAG Legal Doc Bot", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = tempfile.mkdtemp()


# ── /upload ──────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    """Accept one or more PDF files, chunk + embed + index them."""
    saved_paths = []
    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(400, f"{file.filename} is not a PDF.")
        dest = os.path.join(UPLOAD_DIR, file.filename)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_paths.append(dest)

    num_chunks, status = process_pdfs_and_index(saved_paths)
    return {"status": status, "num_chunks": num_chunks, "files": [f.filename for f in files]}


# ── /query ───────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str

@app.post("/query")
async def query(req: QueryRequest):
    """Answer a question using the indexed documents."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    result = answer_query(req.question)
    return result


# ── /status ──────────────────────────────────────────────────────────────────
@app.get("/status")
def status():
    return {"indexed": index_exists()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=False)
