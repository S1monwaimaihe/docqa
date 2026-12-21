import threading
import time

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

import app as app_mod
import images
import ingest
from auth import UserStore
from conversation import ConversationStore
from ingest_gate import IngestBusyError, IngestGate
from rag import Retriever
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf


@pytest.fixture()
def doc_client(monkeypatch, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ingest, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="upload_guard_chunks", registry_path=":memory:")
    retriever = Retriever.__new__(Retriever)
    retriever.store = store
    retriever.model = FakeEmbedModel()
    retriever.top_k = 4
    retriever.dense_top_n = 20
    retriever.rerank_top_n = 15
    retriever.reranker = None
    retriever.refresh()
    monkeypatch.setattr(app_mod, "Retriever", lambda *a, **k: retriever)
    monkeypatch.setattr(app_mod, "ConversationStore", lambda: ConversationStore(":memory:"))
    monkeypatch.setattr(app_mod, "UserStore", lambda: UserStore(":memory:"))
    monkeypatch.setattr(app_mod.settings, "upload_watch_interval", 0)
    monkeypatch.setattr(app_mod.settings, "metrics_db", ":memory:")
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "ok [x.pdf 第1页]")
    monkeypatch.setattr(app_mod, "chat_stream", lambda prompt: iter(["ok"]))
    with TestClient(app_mod.app) as c:
        reg = c.post("/auth/register", json={"username": "uploader", "password": "password123"})
        assert reg.status_code == 201
        yield c


def make_blank_pdf(pages: int) -> bytes:
    import io

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_parse_pdf_enforces_page_limit_and_timeout(monkeypatch):
    pdf = make_pdf("CT-001 timeout test")
    with pytest.raises(ValueError, match="页数"):
        ingest.parse_pdf(make_blank_pdf(3), max_pages=2)

    ticks = iter([0.0, 100.0])
    monkeypatch.setattr(ingest.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError, match="解析超时"):
        ingest.parse_pdf(pdf, max_pages=10, max_seconds=1.0)


def test_ingest_gate_limits_queue_and_timeout():
    gate = IngestGate(max_active=1, max_waiting=1, wait_timeout=1.0)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with gate.slot():
                time.sleep(0.05)
        except BaseException as exc:  # pragma: no cover - defensive
            errors.append(exc)

    with gate.slot():
        thread = threading.Thread(target=worker)
        thread.start()
        time.sleep(0.02)
        assert gate.waiting == 1
        with pytest.raises(IngestBusyError, match="繁忙"):
            with gate.slot():
                pass
    thread.join(timeout=2)
    assert errors == []
    assert gate.active == 0 and gate.waiting == 0

    gate2 = IngestGate(max_active=1, max_waiting=1, wait_timeout=0.03)
    with gate2.slot():
        started = time.monotonic()
        with pytest.raises(IngestBusyError, match="超时"):
            with gate2.slot():
                pass
        assert time.monotonic() - started >= 0.02


def test_upload_rejects_pdf_over_page_limit(doc_client, monkeypatch):
    monkeypatch.setattr(app_mod.settings, "max_pdf_pages", 2)
    data = make_blank_pdf(3)
    r = doc_client.post("/documents", files={"file": ("big.pdf", data, "application/pdf")})
    assert r.status_code == 400
    assert "页数" in r.json()["detail"]


def test_upload_returns_408_on_timeout_and_429_when_busy(doc_client, monkeypatch):
    pdf = make_pdf("CT-001 upload timeout")

    def slow_ingest(*args, **kwargs):
        raise TimeoutError("PDF 解析超时（超过 1 秒）")

    monkeypatch.setattr(app_mod, "ingest_pdf", slow_ingest)
    r = doc_client.post("/documents", files={"file": ("slow.pdf", pdf, "application/pdf")})
    assert r.status_code == 408 and "超时" in r.json()["detail"]
    monkeypatch.undo()

    gate = IngestGate(max_active=1, max_waiting=0, wait_timeout=0.1)
    monkeypatch.setattr(app_mod, "upload_gate", gate)
    with gate.slot():
        r2 = doc_client.post("/documents", files={"file": ("busy.pdf", pdf, "application/pdf")})
    assert r2.status_code == 429 and "Retry-After" in r2.headers
