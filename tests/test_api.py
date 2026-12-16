import pytest
from fastapi.testclient import TestClient

import app as app_mod
from llm import LLMError


class FakeRetriever:
    chunks = [{"page": 201, "text": "T-081"}, {"page": 200, "text": "T-081 续"}]

    def __init__(self, *args, **kwargs):
        pass

    def search(self, question):
        return [
            {"page": 201, "text": "T-081 非预瞄位", "score": 0.8122},
            {"page": 200, "text": "T-081 续", "score": 0.8041},
        ]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(app_mod, "Retriever", FakeRetriever)
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "这是回答 [第201页]")

    def fake_stream(prompt):
        yield "这"
        yield "是流式回答"

    monkeypatch.setattr(app_mod, "chat_stream", fake_stream)
    with TestClient(app_mod.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": 2}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "docqa" in r.text


def test_ask_ok(client):
    r = client.post("/ask", json={"question": "T-081 讲了什么？"})
    assert r.status_code == 200
    body = r.json()
    assert "第201页" in body["answer"]
    assert [s["page"] for s in body["sources"]] == [201, 200]


def test_ask_empty_question_422(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_too_long_422(client):
    assert client.post("/ask", json={"question": "a" * 501}).status_code == 422


def test_ask_llm_error_returns_502(client, monkeypatch):
    def boom(prompt):
        raise LLMError("上游挂了")

    monkeypatch.setattr(app_mod, "chat", boom)
    r = client.post("/ask", json={"question": "ping"})
    assert r.status_code == 502
    assert "上游挂了" in r.json()["detail"]


def test_ask_stream_ok(client):
    with client.stream("POST", "/ask/stream", json={"question": "T-081"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    assert "event: sources" in body
    assert '"page": 201' in body
    assert '"delta": "这"' in body
    assert "event: done" in body
    assert "[DONE]" in body


def test_ask_stream_error_event(client, monkeypatch):
    def broken(prompt):
        raise LLMError("流中断")
        yield ""

    monkeypatch.setattr(app_mod, "chat_stream", broken)
    with client.stream("POST", "/ask/stream", json={"question": "ping"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "event: error" in body
    assert "流中断" in body
    assert "event: done" not in body
