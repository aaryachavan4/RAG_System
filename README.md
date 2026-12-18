# RAG System

Ask questions about your PDFs and get answers **grounded in the documents**, with the sources they came from.

**Stack:** Python · FastAPI · PostgreSQL + pgvector · sentence-transformers · Redis · Claude API (Gemini optional)

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        P[PDF] --> X[pdfplumber<br/>text extraction] --> C[Chunking<br/>250 words, 50 overlap] --> E1[MiniLM embeddings<br/>384-dim]
        E1 --> DB[(PostgreSQL<br/>pgvector + HNSW)]
    end
    subgraph Query
        Q[Question] --> R{Redis<br/>cache?}
        R -- hit --> A[Answer + sources]
        R -- miss --> E2[Embed question] --> S[Top-5 cosine<br/>similarity search]
        DB --> S
        S --> L[Claude<br/>answer ONLY from excerpts] --> A
        A --> R
    end
```

1. **Extract.** `pdfplumber` pulls text from each page and skips image-only pages.
2. **Chunk.** The text is split into 250-word chunks with a 50-word overlap, so a sentence cut at a boundary still appears whole in one chunk.
3. **Embed and store.** `all-MiniLM-L6-v2` turns each chunk into a normalised 384-dim vector, stored in PostgreSQL with **pgvector**. An **HNSW index** makes nearest-neighbour search fast. Re-ingesting a PDF replaces its old chunks.
4. **Retrieve.** The question is embedded the same way, and pgvector returns the 5 closest chunks by **cosine distance** (`<=>`).
5. **Generate, grounded.** The chunks are sent to **Claude** as numbered excerpts. The system prompt allows answering *only* from them, requires citations like `[1]`, and says "Sorry, I couldn't find that in the documents." instead of guessing.
6. **Cache.** Answers are cached in **Redis**, keyed by the normalised question, the LLM provider and a documents version. Repeated questions skip the database and the LLM. Ingesting a new PDF bumps the version, which invalidates old answers. If Redis is down, the app still works, just uncached.

## API

| Method | Endpoint | What it does |
|---|---|---|
| `POST` | `/ingest` | Upload a PDF (multipart `file`). Runs extract → chunk → embed → store |
| `POST` | `/user_query` | `{"prompt": "..."}` → answer, sources, cached flag |
| `GET` | `/documents` | Ingested PDFs and chunk counts |
| `GET` | `/health` | Status, LLM provider, cache on/off |

Interactive docs: `http://127.0.0.1:8000/docs`

Example response:

```json
{
  "answer": "The paper proposes ... [1][3]",
  "sources": [
    {"source": "test_file.pdf", "chunk_no": 1, "similarity": 0.71, "preview": "..."}
  ],
  "cached": false,
  "provider": "claude"
}
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # add PASSWORD and ANTHROPIC_API_KEY
docker compose up -d          # PostgreSQL+pgvector and Redis
                              # (or use your local Postgres: CREATE EXTENSION vector;)

python ingest.py test_file.pdf      # or upload via POST /ingest
uvicorn main:app --reload
```

```bash
curl -X POST localhost:8000/user_query -H "Content-Type: application/json" \
     -d '{"prompt": "What is this document about?"}'
```

**Switching LLM:** set `LLM_PROVIDER=gemini` in `.env`. The rest of the system is unchanged. The cache is keyed per provider.

## Tests

```bash
pytest -v
```

24 tests, with no database, Redis or API key needed (those are faked). They cover chunk sizes and overlap, skipping image-only pages, the pgvector literal format, the grounded prompt and numbered sources, the request sent to the Claude SDK, the provider switch, cache hits, normalisation, invalidation and Redis-down fallback, and the API endpoints (query, caching, ingest, validation).

## Database schema

```sql
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    pdf_source VARCHAR(255),
    chunk_no INT,
    chunk_text TEXT,
    embedded_vector vector(384),
    created_at TIMESTAMP DEFAULT NOW()
);
CREATE INDEX ON documents USING hnsw (embedded_vector vector_cosine_ops);

CREATE TABLE prompts (            -- query log
    id SERIAL PRIMARY KEY,
    prompt_text TEXT,
    answer TEXT,
    cached BOOLEAN,
    created_at TIMESTAMP DEFAULT NOW()
);
```

The app creates these on startup (`db.init_schema()`).

## Project structure

```
main.py        FastAPI app and endpoints
pipeline.py    PDF extraction, chunking, embeddings
db.py          pgvector schema, storage, similarity search, query log
llm.py         grounded prompt, Claude / Gemini providers
cache.py       Redis answer cache
ingest.py      CLI ingestion
config.py      settings from .env
tests/         pytest suite
```

## Limitations and next steps

- Word-based chunking ignores sentence and section boundaries. Token- or sentence-aware chunking would retrieve better.
- Retrieval is pure vector search. Adding keyword search (hybrid / BM25) and a re-ranker would help with exact terms.
- No authentication on the API.
- Scanned PDFs need OCR (e.g. Tesseract), because they currently have no extractable text.
