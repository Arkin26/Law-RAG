# LegalMind RAG API

LegalMind is a production-oriented legal document RAG API built with FastAPI. It ingests PDF contracts and case law, indexes them with hybrid dense+sparse retrieval, reranks candidates with a cross-encoder, and answers natural-language questions with source citations.

## Problem Statement

Legal RAG is hard because:

- Legal language is precise: paraphrase-only retrieval misses exact clause terms like "indemnification" or "force majeure".
- Citations must be exact: lawyers need document name, section context, and page number — not approximate references.
- Documents are long and structurally uneven: headers, exhibits, and multi-column layouts break naive chunking.
- Cost matters for portfolio and startup deployments: embedding millions of clauses with paid APIs is not viable early on.

LegalMind addresses this with local embeddings, hybrid retrieval, reranking, and citation-grounded generation.

## Architecture

```
PDF Upload
   │
   ▼
PyMuPDF parsing (page-aware text)
   │
   ▼
RecursiveCharacterTextSplitter (512/100)
   │
   ▼
MiniLM embeddings (384d, local)
   │
   ▼
Qdrant hybrid index (dense + sparse BM25-style)
   │
   ▼
Cross-encoder reranking (top 5)
   │
   ▼
Groq Llama 3.1 8B Instant (streaming)
   │
   ▼
Answer + citations + query logs
```

## Technology Choices

| Component | Choice | Why |
|---|---|---|
| Vector DB | Qdrant (local/Railway) | Native hybrid search, self-hostable, no per-query billing |
| Embeddings | `all-MiniLM-L6-v2` | Free, fast on CPU, strong baseline for semantic retrieval |
| Reranker | `ms-marco-MiniLM-L-6-v2` | Local cross-encoder significantly improves legal precision |
| LLM | Groq `llama-3.1-8b-instant` | Free-tier friendly, low-latency streaming |
| Metadata DB | PostgreSQL | Durable document metadata, query logs, tenant filtering |
| API | FastAPI + async SQLAlchemy | Async-first ingestion and query pipelines |

Alternatives considered:

- Pinecone: excellent managed UX, but paid and less control for hybrid tuning.
- OpenAI embeddings: higher quality, but cost and external dependency for a portfolio project.
- OpenAI GPT: stronger reasoning, but Groq free tier is better for demo/deploy cost profile.

## Chunking Strategy

- `chunk_size=512` characters: fits most clause-level paragraphs in contracts.
- `chunk_overlap=100` characters: prevents clause boundaries from being split across chunks.
- Page metadata is preserved through parse → chunk → vector payload for exact citations.

## Known Limitations

- OCR-less PDF parsing: scanned image PDFs without text layers are not supported.
- Single-node local models: embedding/reranking throughput is CPU-bound.
- Basic sparse vectors: production systems may prefer learned sparse models (SPLADE) or FastEmbed BM25.
- No auth yet: `tenant_id` is present as a multi-tenancy hook, but JWT enforcement is not wired.

At scale, I would add:

- Async ingestion queue (Celery/Arq) for large uploads
- Per-tenant collection isolation in Qdrant
- OCR pipeline for scanned filings
- AuthN/AuthZ middleware and audit trails
- Observability (OpenTelemetry + Prometheus)

## Local Setup

### Prerequisites

- Python 3.12+
- Docker Desktop
- Groq API key (free tier)

### API Keys Checklist

```
[ ] GROQ_API_KEY
    → Sign up free at: https://console.groq.com
    → No credit card required
    → Go to: API Keys → Create API Key
    → Model to use: llama-3.1-8b-instant

[ ] No other external API keys needed.
    Qdrant runs locally via Docker.
    Embeddings and reranker run locally.
    PostgreSQL runs locally via Docker for dev, Railway provides it on deploy.
```

### Sample Documents Checklist

```
[ ] NDAs & Contracts (plain text/PDF):
    → https://www.lawinsider.com/contracts
    → Search "NDA", "Software License Agreement", "Employment Agreement"
    → Download 3-5 PDFs

[ ] Indian Case Laws (optional):
    → https://indiankanoon.org

[ ] US Contract Templates:
    → https://www.sec.gov/cgi-bin/browse-edgar
    → Or: https://opencontractsdata.legal

Place all downloaded PDFs into: storage/pdfs/sample_docs/
```

### Run Locally

```bash
cd legalmind
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# set GROQ_API_KEY in .env

docker compose up -d
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

PostgreSQL is exposed on host port `5433` to avoid conflicts with existing local Postgres instances.

### Run Tests

```bash
pytest tests/ -v
```

## Railway Deployment

1. Push repository to GitHub.
2. Create Railway project from repo.
3. Add PostgreSQL plugin.
4. Add Qdrant service (Railway template).
5. Set environment variables:
   - `GROQ_API_KEY`
   - `DATABASE_URL` (Railway Postgres)
   - `QDRANT_URL` (Railway Qdrant)
   - `JWT_SECRET`
   - `ENVIRONMENT=production`
   - `STORAGE_PATH=/app/storage/pdfs`
6. Deploy and verify `/health`.

`railway.toml` runs migrations before app startup.

## Example API Calls

### Health

```bash
curl http://localhost:8000/health
```

### Upload PDF

```bash
curl -X POST "http://localhost:8000/documents/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@storage/pdfs/sample_docs/sample_contract.pdf"
```

### Query (non-streaming)

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the termination clauses?"}'
```

### Query (streaming)

```bash
curl -N -X POST "http://localhost:8000/query/stream" \
  -H "Content-Type: application/json" \
  -d '{"question":"What confidentiality obligations apply?"}'
```

### Metrics

```bash
curl http://localhost:8000/metrics
```

## Project Structure

- `app/routers/` — HTTP endpoints
- `app/services/` — ingestion, retrieval, reranking, LLM
- `app/models/` — SQLAlchemy models
- `app/schemas/` — Pydantic request/response models
- `migrations/` — Alembic migrations
- `tests/` — phase-based integration tests
