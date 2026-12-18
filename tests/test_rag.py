"""Tests run without PostgreSQL, Redis or any API key: those parts are faked.

    pytest -v
"""

import io
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cache as cache_mod   # noqa: E402
import config               # noqa: E402
import db                   # noqa: E402
import llm                  # noqa: E402
import pipeline             # noqa: E402


# --------------------------------------------------------------------------- chunking

def test_chunks_have_size_and_overlap():
    words = [f"w{i}" for i in range(600)]
    chunks = pipeline.chunk_text(" ".join(words), chunk_size=250, overlap=50)
    assert len(chunks) == 3                                   # starts at 0, 200, 400
    assert all(len(c.split()) <= 250 for c in chunks)
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]  # 50-word overlap
    assert chunks[-1].split()[-1] == "w599"                   # nothing lost at the end


def test_no_tiny_duplicate_tail_chunk():
    chunks = pipeline.chunk_text(" ".join(["x"] * 250), chunk_size=250, overlap=50)
    assert len(chunks) == 1


def test_short_and_empty_text():
    assert pipeline.chunk_text("just a few words") == ["just a few words"]
    assert pipeline.chunk_text("") == []


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        pipeline.chunk_text("a b c", chunk_size=10, overlap=10)


# --------------------------------------------------------------------------- PDF extraction

def test_extract_skips_image_only_pages(monkeypatch):
    class Page:
        def __init__(self, t): self.t = t
        def extract_text(self): return self.t

    class FakePDF:
        pages = [Page("page one"), Page(None), Page("page three")]
        def __enter__(self): return self
        def __exit__(self, *a): pass

    monkeypatch.setattr(pipeline.pdfplumber, "open", lambda p: FakePDF())
    assert pipeline.extract_text("x.pdf") == "page one\npage three"


def test_extract_real_pdf():
    pdf = os.path.join(os.path.dirname(__file__), "..", "test_file.pdf")
    if not os.path.exists(pdf):
        pytest.skip("test_file.pdf not present")
    assert len(pipeline.extract_text(pdf)) > 100


# --------------------------------------------------------------------------- db helpers

def test_pgvector_literal():
    assert db.to_pgvector([0.5, -1, 2.25]) == "[0.5,-1,2.25]"


def test_conninfo_includes_password_only_if_set(monkeypatch):
    monkeypatch.setattr(config, "DB_PASSWORD", "")
    assert "password" not in config.db_conninfo()
    monkeypatch.setattr(config, "DB_PASSWORD", "pw")
    assert "password=pw" in config.db_conninfo()


# --------------------------------------------------------------------------- LLM layer

CHUNKS = [
    {"source": "a.pdf", "chunk_no": 3, "text": "The sky is blue.", "similarity": 0.9},
    {"source": "b.pdf", "chunk_no": 1, "text": "Grass is green.", "similarity": 0.7},
]


def test_prompt_contains_numbered_sources_and_question():
    p = llm.build_prompt("What colour is the sky?", CHUNKS)
    assert "[1] (source: a.pdf, chunk 3)" in p and "[2] (source: b.pdf, chunk 1)" in p
    assert p.strip().endswith("Question: What colour is the sky?")


def test_system_prompt_forbids_outside_knowledge():
    assert "ONLY" in llm.SYSTEM_PROMPT and llm.NO_ANSWER in llm.SYSTEM_PROMPT


def test_no_chunks_skips_llm(monkeypatch):
    monkeypatch.setitem(llm.PROVIDERS, "claude", lambda p: pytest.fail("LLM should not be called"))
    monkeypatch.setattr(config, "LLM_PROVIDER", "claude")
    assert llm.answer("anything", []) == llm.NO_ANSWER


def test_provider_switch(monkeypatch):
    monkeypatch.setitem(llm.PROVIDERS, "claude", lambda p: "from claude")
    monkeypatch.setitem(llm.PROVIDERS, "gemini", lambda p: "from gemini")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    assert llm.answer("q", CHUNKS) == "from gemini"
    monkeypatch.setattr(config, "LLM_PROVIDER", "nope")
    with pytest.raises(RuntimeError):
        llm.answer("q", CHUNKS)


def test_claude_request_shape(monkeypatch):
    """Fake the anthropic SDK and check what we send to it."""
    sent = {}

    class Messages:
        def create(self, **kw):
            sent.update(kw)
            block = types.SimpleNamespace(type="text", text=" The sky is blue [1]. ")
            return types.SimpleNamespace(content=[block])

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda api_key: types.SimpleNamespace(messages=Messages())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test-key")

    assert llm.ask_claude("PROMPT") == "The sky is blue [1]."
    assert sent["model"] == config.CLAUDE_MODEL
    assert sent["system"] == llm.SYSTEM_PROMPT
    assert sent["messages"] == [{"role": "user", "content": "PROMPT"}]


def test_claude_without_key_fails_clearly(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm.ask_claude("x")


# --------------------------------------------------------------------------- Redis cache

class FakeRedis:
    def __init__(self): self.d = {}
    def get(self, k): return self.d.get(k)
    def set(self, k, v, ex=None): self.d[k] = v
    def incr(self, k): self.d[k] = str(int(self.d.get(k, 0)) + 1)


def test_cache_roundtrip_and_normalisation():
    c = cache_mod.AnswerCache(client=FakeRedis())
    c.set("What is RAG?", {"answer": "A", "sources": []})
    assert c.get("  what   is rag?  ") == {"answer": "A", "sources": []}
    assert c.get("something else") is None


def test_cache_invalidated_after_ingest():
    c = cache_mod.AnswerCache(client=FakeRedis())
    c.set("q", {"answer": "old"})
    c.invalidate()
    assert c.get("q") is None


def test_cache_keyed_by_provider(monkeypatch):
    c = cache_mod.AnswerCache(client=FakeRedis())
    monkeypatch.setattr(config, "LLM_PROVIDER", "claude")
    c.set("q", {"answer": "claude answer"})
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    assert c.get("q") is None


def test_cache_disabled_when_redis_down(monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", "redis://127.0.0.1:1/0")   # nothing listens on port 1
    c = cache_mod.AnswerCache()
    assert not c.enabled
    assert c.get("q") is None
    c.set("q", {"answer": "x"})   # must not raise
    c.invalidate()


# --------------------------------------------------------------------------- API

@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    import main

    calls = {"llm": 0, "logged": []}
    monkeypatch.setattr(db, "init_schema", lambda: None)
    monkeypatch.setattr(db, "search", lambda emb, k: CHUNKS)
    monkeypatch.setattr(db, "log_prompt", lambda p, a, cached: calls["logged"].append(cached))
    monkeypatch.setattr(db, "list_documents", lambda: [{"source": "a.pdf", "chunks": 3, "ingested_at": "x"}])
    monkeypatch.setattr(pipeline, "embed_one", lambda t: [0.0] * config.EMBEDDING_DIM)

    def fake_llm(q, chunks):
        calls["llm"] += 1
        return "The sky is blue [1]."
    monkeypatch.setattr(llm, "answer", fake_llm)
    monkeypatch.setattr(main, "AnswerCache", lambda: cache_mod.AnswerCache(client=FakeRedis()))

    with TestClient(main.app) as c:
        c.calls = calls
        yield c


def test_query_returns_answer_and_sources(client):
    r = client.post("/user_query", json={"prompt": "What colour is the sky?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "The sky is blue [1]."
    assert body["cached"] is False
    assert [s["source"] for s in body["sources"]] == ["a.pdf", "b.pdf"]
    assert body["sources"][0]["similarity"] == 0.9


def test_second_identical_query_is_cached(client):
    client.post("/user_query", json={"prompt": "What colour is the sky?"})
    r = client.post("/user_query", json={"prompt": "what colour is the SKY?"})
    assert r.json()["cached"] is True
    assert client.calls["llm"] == 1
    assert client.calls["logged"] == [False, True]


def test_empty_prompt_rejected(client):
    assert client.post("/user_query", json={"prompt": ""}).status_code == 422


def test_ingest_rejects_non_pdf(client):
    r = client.post("/ingest", files={"file": ("notes.txt", io.BytesIO(b"hi"), "text/plain")})
    assert r.status_code == 400


def test_ingest_pdf_and_invalidate_cache(client, monkeypatch):
    client.post("/user_query", json={"prompt": "q"})
    monkeypatch.setattr(pipeline, "ingest_pdf", lambda path, source_name: 7)
    r = client.post("/ingest", files={"file": ("paper.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")})
    assert r.json() == {"source": "paper.pdf", "chunks_stored": 7}
    assert client.post("/user_query", json={"prompt": "q"}).json()["cached"] is False   # cache was invalidated


def test_health_and_documents(client):
    assert client.get("/health").json()["cache"] is True
    assert client.get("/documents").json()[0]["source"] == "a.pdf"
