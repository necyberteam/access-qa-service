# access-qa-service

A pgvector-backed Q&A retrieval service (Python/FastAPI, port 8001): semantic search over verified
Q&A pairs, served via `/search`. Syncs from Argilla as the source of truth.

> **On hold.** This service is **not wired into the runtime agent** — `access-agent` retrieves
> documents from UKY's RAG (chat-mcp), not from here (see `access-qa-planning/decisions/002` and the
> agent's tool layer). Treat this repo as a maintained-but-dormant alternative RAG path.

## Where this sits

Designed to be queried by `access-agent` over HTTP; fed by `access-qa-extraction` →
`access-argilla` → this service's pgvector DB. Architecture context:
`access-qa-planning/decisions/002-uky-rag-over-pgvector.md`.

## Run / test

```bash
docker-compose up -d                      # PostgreSQL+pgvector (5433) and Redis (6380)
pip install -e ".[dev]"
uvicorn src.access_qa_service.main:app --reload --port 8001
pytest && mypy src && ruff check src      # test, types, lint
```

## Conventions & gotchas

- Requires **PostgreSQL + pgvector** (port 5433) and **Redis** (port 6380) from `docker-compose.yml`.
- HNSW index on embeddings; similarity cutoff via `RAG_SIMILARITY_THRESHOLD` (default 0.85).
- Stored answers carry citation markers like `<<SRC:domain:resource>>` for citation validation.

## Key paths

`src/access_qa_service/` (service code) · `docker-compose.yml` (db/redis) · `pyproject.toml`.
