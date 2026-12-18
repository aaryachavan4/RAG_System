"""PostgreSQL + pgvector: schema, storing chunks, similarity search, prompt log."""

import psycopg

import config

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              SERIAL PRIMARY KEY,
    pdf_source      VARCHAR(255),
    chunk_no        INT,
    chunk_text      TEXT,
    embedded_vector vector({config.EMBEDDING_DIM}),
    created_at      TIMESTAMP DEFAULT NOW()
);

-- HNSW index: fast approximate nearest-neighbour search with cosine distance
CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedded_vector vector_cosine_ops);

CREATE TABLE IF NOT EXISTS prompts (
    id          SERIAL PRIMARY KEY,
    prompt_text TEXT
);
ALTER TABLE prompts ADD COLUMN IF NOT EXISTS answer     TEXT;
ALTER TABLE prompts ADD COLUMN IF NOT EXISTS cached     BOOLEAN DEFAULT FALSE;
ALTER TABLE prompts ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT NOW();
"""


def connect():
    return psycopg.connect(config.db_conninfo())


def to_pgvector(embedding) -> str:
    """Python list of floats -> pgvector text literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.7g}" for x in embedding) + "]"


def init_schema():
    with connect() as conn:
        conn.execute(SCHEMA)


def store_chunks(source: str, chunks: list[str], embeddings: list[list[float]]) -> int:
    """Replace all chunks of `source` (so re-ingesting a PDF doesn't duplicate it)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE pdf_source = %s", (source,))
        cur.executemany(
            "INSERT INTO documents (pdf_source, chunk_no, chunk_text, embedded_vector) "
            "VALUES (%s, %s, %s, %s::vector)",
            [(source, i + 1, text, to_pgvector(emb)) for i, (text, emb) in enumerate(zip(chunks, embeddings))],
        )
    return len(chunks)


def search(query_embedding, k: int = config.TOP_K) -> list[dict]:
    """Return the k chunks closest to the query (cosine distance, smaller = closer)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT pdf_source, chunk_no, chunk_text, embedded_vector <=> %s::vector AS distance "
            "FROM documents ORDER BY distance LIMIT %s",
            (to_pgvector(query_embedding), k),
        )
        return [
            {"source": src, "chunk_no": no, "text": text, "similarity": round(1 - float(dist), 4)}
            for src, no, text, dist in cur.fetchall()
        ]


def list_documents() -> list[dict]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT pdf_source, COUNT(*), MAX(created_at) FROM documents GROUP BY pdf_source ORDER BY 1")
        return [{"source": s, "chunks": n, "ingested_at": str(t)} for s, n, t in cur.fetchall()]


def log_prompt(prompt: str, answer: str, cached: bool):
    with connect() as conn:
        conn.execute("INSERT INTO prompts (prompt_text, answer, cached) VALUES (%s, %s, %s)", (prompt, answer, cached))
