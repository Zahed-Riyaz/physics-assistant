# Physics Research Assistant — RAG Agent

A local, research-grade Physics RAG agent. Reads arXiv papers and PDFs, retrieves equation-aware chunks via FAISS, and reasons with a local Ollama LLM.

## Setup

### 1. Install dependencies
```bash
cd physics-rag-agent
pip install -r requirements.txt
```

### 2. Install and start Ollama
```bash
# macOS
brew install ollama
ollama pull mistral     # or: ollama pull llama3
ollama serve            # in a separate terminal
```

### 3. Copy .env
```bash
cp .env.example .env
```

## Usage

### CLI (recommended)
```bash
python cli/main.py
```

**CLI commands:**
```
/ingest arxiv:2309.10305     — download + index a paper
/ingest ~/Downloads/paper.pdf  — index a local PDF
/mode formal                   — switch to formal derivation mode
/mode intuitive                — switch to Feynman-style mode
/mode research                 — compare approaches, extract assumptions
/mode problem                  — Socratic questioning mode
/search schwinger mechanism    — live arXiv search
/status                        — check Ollama + index stats
/help                          — show all commands
```

### API server
```bash
uvicorn api.main:app --reload --port 8001
```

**Endpoints:**
```
POST /ingest           { "arxiv_id": "2309.10305" }
POST /query            { "question": "...", "mode": "intuitive" }
GET  /query/stream     ?question=...&mode=formal
GET  /search/arxiv     ?q=schwinger+mechanism
GET  /index/stats
GET  /health
```

## Architecture

```
Query
  │
  ├─ Tool detection ──► arXiv live search (if "find papers about X")
  │                 ──► SymPy (if "simplify $e^{i\pi}$")
  │
  ├─ Retrieval
  │     ├─ FAISS dense search (all-MiniLM-L6-v2 embeddings)
  │     └─ Equation boost (LaTeX token overlap)
  │
  ├─ Prompt construction (mode-specific system prompt)
  │
  └─ Ollama LLM (mistral / llama3, streaming)
        │
        └─ Structured response with citations
```

## Modes

| Mode | Behavior |
|---|---|
| `intuitive` | Physical picture first, Feynman style |
| `formal` | Full rigorous derivations, all steps |
| `research` | Assumption extraction, cross-paper comparison |
| `problem` | Socratic — asks guiding questions |

## Extending

- **Add more models**: change `OLLAMA_MODEL` in `.env`
- **Better embeddings**: swap `all-MiniLM-L6-v2` for `all-mpnet-base-v2` in `config.py`
- **Larger index**: FAISS `IndexFlatIP` scales to millions of chunks
- **Equation graph**: build a NetworkX graph over equation chunks (future)
