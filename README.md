# Enterprise Document Intelligence — RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for contextual question-answering over enterprise documents. Upload PDF, DOCX, or TXT files and ask natural language questions — answers are grounded exclusively in your uploaded document corpus.

---

## Overview

Enterprise Document Intelligence ingests documents, splits them into semantically meaningful chunks, generates vector embeddings, and stores them in a FAISS index. When a user asks a question, the system retrieves the most relevant chunks via cosine similarity, constructs a grounded prompt, and sends it to a locally running Ollama LLM for answer generation.

Key capabilities:
- **Multi-format ingestion** — PDF (page-level), DOCX, and TXT
- **Semantic chunking** — LangChain RecursiveCharacterTextSplitter with configurable size/overlap
- **Fast vector search** — FAISS IndexFlatIP with L2-normalized embeddings
- **Local LLM inference** — Ollama (Mistral, Llama3, or any supported model)
- **Streaming responses** — Server-Sent Events for real-time answer delivery
- **Full CRUD** — Upload, query, list, and delete documents via REST API

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                         │
│                         (src/main.py)                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  Upload   │    │    Query     │    │   Documents  │              │
│  │ Endpoint  │    │  Endpoint    │    │  Endpoints   │              │
│  └────┬─────┘    └──────┬───────┘    └──────┬───────┘              │
│       │                 │                    │                       │
│       ▼                 ▼                    ▼                       │
│  ┌─────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │Document │    │   RAG        │    │  FAISS Store  │              │
│  │ Loader  │    │  Pipeline    │    │  (List/Del)   │              │
│  │(PDF/DOCX│    │              │    │               │              │
│  │  /TXT)  │    └──────┬───────┘    └───────────────┘              │
│  └────┬────┘           │                                            │
│       │           ┌────┴─────┐                                      │
│       ▼           ▼          ▼                                      │
│  ┌─────────┐ ┌────────┐ ┌────────┐                                │
│  │  Text   │ │Retriev-│ │ Ollama │                                │
│  │Splitter │ │  er    │ │ Client │                                │
│  └────┬────┘ └───┬────┘ └───┬────┘                                │
│       │          │           │                                      │
│       ▼          ▼           ▼                                      │
│  ┌──────────────────┐  ┌──────────┐                                │
│  │  SentenceTransf. │  │  Ollama  │                                │
│  │  (all-MiniLM-    │  │  Server  │                                │
│  │   L6-v2)         │  │ (mistral)│                                │
│  └────────┬─────────┘  └──────────┘                                │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────┐                                              │
│  │   FAISS Index    │                                              │
│  │  (IndexFlatIP)   │                                              │
│  │  + metadata.json │                                              │
│  └──────────────────┘                                              │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component         | Technology                          | Purpose                         |
|-------------------|-------------------------------------|---------------------------------|
| Web Framework     | FastAPI + Uvicorn                   | Async REST API server           |
| RAG Orchestration | LangChain                           | Text splitting, pipeline tools  |
| Vector Database   | FAISS (faiss-cpu)                   | Similarity search + persistence |
| Embeddings        | SentenceTransformers (all-MiniLM-L6-v2) | 384-dim text embeddings    |
| LLM               | Ollama (Mistral / Llama3)           | Local language model inference  |
| Doc Parsing       | PyPDF2, docx2txt                    | PDF and DOCX text extraction    |
| Validation        | Pydantic v2                         | Request/response schemas        |
| HTTP Client       | httpx                               | Async Ollama API communication  |
| Logging           | loguru                              | Structured logging              |
| Testing           | pytest + httpx                      | Async API and unit tests        |

---

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running locally
- **Git** for cloning the repository
- ~500 MB disk space for the embedding model (downloaded on first run)

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-org/enterprise-doc-intelligence.git
cd enterprise-doc-intelligence

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env if you need to change defaults (model, paths, etc.)
```

---

## Ollama Setup

Ollama runs LLMs locally. Install it for your platform:

```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama

# Windows
# Download from https://ollama.com/download/windows
```

Start the Ollama server and pull the default model:

```bash
# Start Ollama (runs in background)
ollama serve

# Pull the Mistral model (default)
ollama pull mistral

# (Optional) Pull Llama3 as a fallback
ollama pull llama3
```

Verify Ollama is running:

```bash
curl http://localhost:11434/api/tags
```

---

## Running the API

```bash
# Development mode with auto-reload
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at `http://localhost:8000`.

---

## API Documentation

Once the server is running, interactive docs are available at:

- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Curl Examples

### 1. Health Check

```bash
curl -s http://localhost:8000/api/v1/health | python -m json.tool
```

Response:
```json
{
    "status": "healthy",
    "ollama_connected": true,
    "faiss_loaded": true,
    "model": "mistral",
    "embedding_model": "all-MiniLM-L6-v2",
    "total_documents": 0
}
```

### 2. Upload a Document

```bash
# Upload a PDF
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@/path/to/your/document.pdf"

# Upload a TXT file
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@/path/to/your/notes.txt"

# Upload a DOCX file
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@/path/to/your/report.docx"
```

Response:
```json
{
    "doc_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "filename": "document.pdf",
    "chunks_created": 12,
    "file_size_kb": 245.5,
    "status": "success",
    "message": "Document uploaded and indexed successfully."
}
```

### 3. Query Documents

```bash
# Non-streaming query
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the company revenue for Q3 2024?",
    "top_k": 4,
    "stream": false
  }'
```

Response:
```json
{
    "answer": "According to the financial report, the company revenue for Q3 2024 was $42 million.",
    "sources": [
        {
            "text": "Q3 2024 revenue reached $42 million...",
            "filename": "financials_2024.pdf",
            "page": 3,
            "doc_id": "a1b2c3d4-...",
            "score": 0.9234
        }
    ],
    "question": "What is the company revenue for Q3 2024?",
    "processing_time_ms": 1523.45
}
```

```bash
# Streaming query (Server-Sent Events)
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Summarize the security policy",
    "top_k": 4,
    "stream": true
  }'
```

### 4. List All Documents

```bash
curl -s http://localhost:8000/api/v1/documents | python -m json.tool
```

Response:
```json
{
    "documents": [
        {
            "doc_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
            "filename": "financials_2024.pdf",
            "chunk_count": 12,
            "uploaded_at": "2024-12-15T10:30:00+00:00"
        }
    ],
    "total": 1
}
```

### 5. Delete a Document

```bash
curl -X DELETE http://localhost:8000/api/v1/documents/a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

Response:
```json
{
    "doc_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "filename": "financials_2024.pdf",
    "status": "success",
    "message": "Document 'financials_2024.pdf' deleted (12 chunks removed)."
}
```

---

## Running Tests

```bash
# Run all tests with verbose output
pytest tests/ -v

# Run a specific test file
pytest tests/test_upload.py -v
pytest tests/test_query.py -v
pytest tests/test_faiss_store.py -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Deployment

### Dockerfile

```dockerfile
# ---- Build Stage ----
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Runtime Stage ----
FROM python:3.11-slim

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/ ./src/
COPY .env.example ./.env
COPY requirements.txt .

# Create data directories
RUN mkdir -p data/documents data/faiss_index logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/api/v1/health'); r.raise_for_status()"

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### docker-compose.yml

```yaml
version: "3.9"

services:
  ollama:
    image: ollama/ollama:latest
    container_name: ollama
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    deploy:
      resources:
        reservations:
          memory: 4G
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:11434/api/tags"]
      interval: 30s
      timeout: 10s
      retries: 5

  app:
    build: .
    container_name: enterprise-doc-intelligence
    ports:
      - "8000:8000"
    env_file:
      - .env
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
    volumes:
      - app_data:/app/data
      - app_logs:/app/logs
    depends_on:
      ollama:
        condition: service_healthy
    restart: unless-stopped

volumes:
  ollama_data:
  app_data:
  app_logs:
```

```bash
# Build and start all services
docker compose up -d --build

# Pull the model inside the Ollama container
docker exec ollama ollama pull mistral

# View logs
docker compose logs -f app
```

---

## Environment Variables

| Variable            | Default                    | Description                                      |
|---------------------|----------------------------|--------------------------------------------------|
| `OLLAMA_BASE_URL`   | `http://localhost:11434`   | Ollama server URL                                |
| `OLLAMA_MODEL`      | `mistral`                  | LLM model name for answer generation             |
| `EMBEDDING_MODEL`   | `all-MiniLM-L6-v2`        | SentenceTransformer model for embeddings         |
| `FAISS_INDEX_PATH`  | `data/faiss_index`         | Directory for persisted FAISS index files         |
| `DOCS_PATH`         | `data/documents`           | Directory for uploaded raw document files         |
| `CHUNK_SIZE`        | `800`                      | Maximum characters per text chunk                |
| `CHUNK_OVERLAP`     | `100`                      | Character overlap between consecutive chunks     |
| `MAX_UPLOAD_SIZE_MB`| `50`                       | Maximum allowed file upload size in megabytes    |
| `TOP_K`             | `4`                        | Default number of chunks retrieved per query     |
| `LOG_LEVEL`         | `INFO`                     | Logging level (DEBUG, INFO, WARNING, ERROR)      |

---

## Troubleshooting

### 1. Ollama connection refused

**Symptom**: Health check shows `"ollama_connected": false`

**Fix**:
```bash
# Ensure Ollama is running
ollama serve

# Verify connectivity
curl http://localhost:11434/api/tags

# If using Docker, check the OLLAMA_BASE_URL points to the container name
# OLLAMA_BASE_URL=http://ollama:11434
```

### 2. Model not found in Ollama

**Symptom**: `500` error when querying with message about model not available

**Fix**:
```bash
# Pull the configured model
ollama pull mistral

# List available models
ollama list
```

### 3. Embedding model download stalls on first run

**Symptom**: API startup takes several minutes or hangs

**Fix**: The `all-MiniLM-L6-v2` model (~80 MB) is downloaded on first launch. Ensure you have internet connectivity. For air-gapped environments, pre-download the model:
```python
from sentence_transformers import SentenceTransformer
SentenceTransformer("all-MiniLM-L6-v2", cache_folder="./models")
```

### 4. FAISS index empty after restart

**Symptom**: Documents were uploaded but are gone after restarting the API

**Fix**: Check that the `FAISS_INDEX_PATH` directory is persistent and writable:
```bash
ls -la data/faiss_index/
# Should contain: index.faiss and metadata.json
```
If using Docker, ensure the volume is mounted correctly.

### 5. Upload rejected with "File type not supported"

**Symptom**: 400 error when uploading a document

**Fix**: Only `.pdf`, `.docx`, and `.txt` files are accepted. Ensure:
- The file has the correct extension (not `.PDF` — case-insensitive matching is used)
- The file is not a renamed file with a wrong extension
- The file does not exceed the `MAX_UPLOAD_SIZE_MB` limit (default 50 MB)

---

## Project Structure

```
enterprise-doc-intelligence/
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── README.md                 # This file
├── requirements.txt          # Pinned Python dependencies
├── data/
│   ├── documents/            # Uploaded raw files (per doc_id subdirectories)
│   └── faiss_index/          # Persisted FAISS index + metadata
├── src/
│   ├── __init__.py
│   ├── main.py               # FastAPI app entry point + lifespan
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py       # Pydantic BaseSettings from .env
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py         # All API endpoint definitions
│   │   └── schemas.py        # Pydantic request/response models
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_loader.py  # PDF, DOCX, TXT parsing
│   │   └── text_splitter.py    # LangChain chunking logic
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_model.py  # SentenceTransformer singleton
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── faiss_store.py      # FAISS CRUD + disk persistence
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py        # Similarity search logic
│   │   └── rag_pipeline.py     # Full RAG orchestration
│   ├── llm/
│   │   ├── __init__.py
│   │   └── ollama_client.py    # Async Ollama API client
│   └── utils/
│       ├── __init__.py
│       ├── file_handler.py     # File save/delete utilities
│       └── logger.py           # loguru configuration
└── tests/
    ├── __init__.py
    ├── test_upload.py          # Upload endpoint tests
    ├── test_query.py           # Query endpoint tests
    └── test_faiss_store.py     # FAISS store unit tests
```

---

## License

This project is for internal enterprise use. See your organization's licensing terms.
