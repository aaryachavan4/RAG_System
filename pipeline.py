"""Document pipeline: PDF -> text -> overlapping chunks -> embeddings."""

from functools import lru_cache

import pdfplumber

import config


def extract_text(pdf_path) -> str:
    """Extract text from every page. Image-only pages return None, so skip them."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split into chunks of `chunk_size` words; consecutive chunks share `overlap` words
    so a sentence cut at a boundary still appears whole in one of them."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):   # last chunk already reaches the end
            break
    return chunks


@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformer once (it's slow), on first use."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    # normalize -> unit vectors, so cosine distance in pgvector is meaningful and consistent
    return get_model().encode(texts, normalize_embeddings=True).tolist()


def embed_one(text: str) -> list[float]:
    return embed([text])[0]


def ingest_pdf(pdf_path, source_name: str | None = None) -> int:
    """Full pipeline for one PDF. Returns number of chunks stored."""
    import os
    import db

    text = extract_text(pdf_path)
    if not text.strip():
        raise ValueError("No extractable text in this PDF (scanned/image-only?)")
    chunks = chunk_text(text)
    embeddings = embed(chunks)
    return db.store_chunks(source_name or os.path.basename(str(pdf_path)), chunks, embeddings)
