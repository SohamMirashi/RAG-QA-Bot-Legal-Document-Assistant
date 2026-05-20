# RAG Q&A Bot — Legal Document Assistant

## Setup (one time)

```bash
# 1. Install Python deps
pip install -r requirements.txt

# 2. Install & start Ollama  (https://ollama.com)
ollama pull llama3      # or: ollama pull mistral
ollama serve            # runs on localhost:11434
```

## Run

```bash
# Option A — single command
bash run.sh

# Option B — two terminals
python backend.py          # terminal 1  → http://localhost:8000
streamlit run app.py       # terminal 2  → http://localhost:8501
```

## Usage

1. Open **http://localhost:8501** in browser
2. Upload legal PDF(s) in the sidebar
3. Click **Index Documents** and wait for confirmation
4. Type a question → click **Ask**

## File overview

| File | Purpose |
|------|---------|
| `rag_engine.py` | Core RAG logic (chunking, FAISS, Ollama) |
| `backend.py` | FastAPI server (`/upload`, `/query`, `/status`) |
| `app.py` | Streamlit UI |
| `requirements.txt` | Python dependencies |
| `run.sh` | Start both servers together |

## Change LLM model

Edit `rag_engine.py` line:
```python
OLLAMA_MODEL = "llama3"   # change to "mistral", "phi3", etc.
```

## API docs

FastAPI auto-generates docs at: **http://localhost:8000/docs**
