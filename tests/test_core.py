from app import graph
from app.ingest import chunk


def test_chunks_respect_size():
    assert all(len(c) <= 1000 for c in chunk("word " * 2000))


def test_refuses_after_one_retry(monkeypatch):
    monkeypatch.setattr(graph.store, "search", lambda q: [])
    monkeypatch.setattr(graph.llm, "chat", lambda *a: "other words")
    out = graph.build_graph().invoke({"question": "unknown thing"})
    assert out["answer"] == graph.NO_ANSWER and out["retried"]


def test_answers_from_docs(monkeypatch):
    monkeypatch.setattr(graph.store, "search", lambda q: [{"source": "a.txt", "text": "x"}])
    monkeypatch.setattr(graph.llm, "chat", lambda *a: "x [1]")
    assert graph.build_graph().invoke({"question": "q"})["answer"] == "x [1]"
