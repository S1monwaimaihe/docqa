import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app as app_mod
from llm import LLMError
from rag import Retriever
from store import DocumentStore


class FakeRetriever:
    chunks = [{"page": 201, "text": "T-081"}, {"page": 200, "text": "T-081 续"}]

    def __init__(self, *args, **kwargs):
        pass

    def search(self, question, doc_id=None):
        return [
            {"page": 201, "text": "T-081 非预瞄位", "score": 0.8122, "doc_id": "anubis", "filename": "anubis.pdf"},
            {"page": 200, "text": "T-081 续", "score": 0.8041, "doc_id": "anubis", "filename": "anubis.pdf"},
        ]


class FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return np.array([[1.0] + [0.0] * 511 for _ in texts], dtype=float)


def make_pdf(text: str) -> bytes:
    w = PdfWriter()
    page = w.add_blank_page(width=300, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = w._add_object(stream)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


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


@pytest.fixture()
def doc_client(monkeypatch):
    store = DocumentStore(url=":memory:", collection="api_test_chunks", registry_path=":memory:")
    retriever = Retriever.__new__(Retriever)
    retriever.store = store
    retriever.model = FakeEmbedModel()
    retriever.top_k = 4
    retriever.dense_top_n = 20
    retriever.rerank_top_n = 15
    retriever.reranker = None
    retriever.refresh()

    monkeypatch.setattr(app_mod, "Retriever", lambda *a, **k: retriever)
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "这是回答 [mini.pdf 第1页]")

    def fake_stream(prompt):
        yield "流式"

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
    assert body["sources"][0]["filename"] == "anubis.pdf"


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
    assert '"filename": "anubis.pdf"' in body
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


def test_documents_upload_list_ask_delete(doc_client):
    assert doc_client.get("/documents").json() == {"documents": []}
    pdf = make_pdf("CT-001 Pistol Navi clear A")
    r = doc_client.post("/documents", files={"file": ("mini.pdf", pdf, "application/pdf")})
    assert r.status_code == 201
    doc = r.json()
    assert doc["filename"] == "mini.pdf"
    assert doc["pages"] == 1 and doc["chunks"] == 1
    doc_id = doc["id"]

    docs = doc_client.get("/documents").json()["documents"]
    assert [d["id"] for d in docs] == [doc_id]

    r = doc_client.post("/ask", json={"question": "CT-001 是什么？"})
    assert r.status_code == 200
    src = r.json()["sources"][0]
    assert src["page"] == 1 and src["doc_id"] == doc_id and src["filename"] == "mini.pdf"

    r = doc_client.post("/ask", json={"question": "CT-001 是什么？", "doc_id": doc_id})
    assert r.status_code == 200
    assert r.json()["sources"][0]["doc_id"] == doc_id

    r = doc_client.post("/ask", json={"question": "ping", "doc_id": "no-such-doc"})
    assert r.status_code == 404

    # 重复上传同一内容 -> 409
    r = doc_client.post("/documents", files={"file": ("mini-copy.pdf", pdf, "application/pdf")})
    assert r.status_code == 409

    # 非 PDF / 空文件 -> 400
    assert doc_client.post("/documents", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 400
    assert doc_client.post("/documents", files={"file": ("empty.pdf", b"", "application/pdf")}).status_code == 400

    assert doc_client.delete(f"/documents/{doc_id}").status_code == 204
    assert doc_client.get("/documents").json() == {"documents": []}
    assert doc_client.post("/ask", json={"question": "ping", "doc_id": doc_id}).status_code == 404
    assert doc_client.delete(f"/documents/{doc_id}").status_code == 404


def test_ask_filters_by_selected_document(doc_client, monkeypatch):
    pdf_a = make_pdf("CT-001 Alpha")
    pdf_b = make_pdf("CT-001 Beta")
    id_a = doc_client.post("/documents", files={"file": ("alpha.pdf", pdf_a, "application/pdf")}).json()["id"]
    id_b = doc_client.post("/documents", files={"file": ("beta.pdf", pdf_b, "application/pdf")}).json()["id"]
    assert id_a != id_b

    prompts = []
    monkeypatch.setattr(app_mod, "chat", lambda prompt: prompts.append(prompt) or "ok [beta.pdf 第1页]")
    r = doc_client.post("/ask", json={"question": "CT-001", "doc_id": id_b})
    assert r.status_code == 200
    assert all(s["doc_id"] == id_b for s in r.json()["sources"])
    assert "beta.pdf" in prompts[-1]
    assert "alpha.pdf" not in prompts[-1]
