"""Settings, read once from .env / environment variables."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- PostgreSQL (pgvector) ---
DB_NAME = os.getenv("DB_NAME", "rag_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("PASSWORD", "")          # kept as PASSWORD for the existing .env
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

# --- Embeddings ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384                               # all-MiniLM-L6-v2 output size
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "250"))  # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "5"))              # chunks retrieved per question

# --- LLM ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "claude").lower()      # "claude" or "gemini"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "800"))

# --- Redis cache ---
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", str(24 * 3600)))


def db_conninfo() -> str:
    parts = [f"dbname={DB_NAME}", f"user={DB_USER}", f"host={DB_HOST}", f"port={DB_PORT}"]
    if DB_PASSWORD:
        parts.append(f"password={DB_PASSWORD}")
    return " ".join(parts)
