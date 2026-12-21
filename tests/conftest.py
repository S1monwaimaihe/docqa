"""共享测试夹具（API TestClient，含登录用户与假检索/LLM）。"""

import os

# 测试走 http TestClient；本地 .env 可能为生产启用 Secure Cookie，这里固定关闭
os.environ["AUTH_COOKIE_SECURE"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app as app_mod  # noqa: E402
from auth import UserStore  # noqa: E402
from conversation import ConversationStore  # noqa: E402


class _FakeRetriever:
    chunks = [{"page": 201, "text": "T-081"}, {"page": 200, "text": "T-081 续"}]

    def __init__(self, *args, **kwargs):
        pass

    def search(self, question, doc_id=None, owner_id=None):
        return [
            {
                "page": 201,
                "text": "T-081 非预瞄位",
                "score": 0.8122,
                "doc_id": "anubis",
                "filename": "anubis.pdf",
                "excerpt": "T-081 非预瞄位",
                "excerpt_start": 0,
                "excerpt_end": 8,
            },
            {
                "page": 200,
                "text": "T-081 续",
                "score": 0.8041,
                "doc_id": "anubis",
                "filename": "anubis.pdf",
                "excerpt": "T-081 续",
                "excerpt_start": 0,
                "excerpt_end": 6,
            },
        ]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(app_mod, "Retriever", _FakeRetriever)
    monkeypatch.setattr(app_mod, "ConversationStore", lambda: ConversationStore(":memory:"))
    monkeypatch.setattr(app_mod, "UserStore", lambda: UserStore(":memory:"))
    monkeypatch.setattr(app_mod.settings, "upload_watch_interval", 0)
    monkeypatch.setattr(app_mod.settings, "metrics_db", ":memory:")
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "这是回答 [第201页]")

    def fake_stream(prompt):
        yield "这"
        yield "是流式回答"

    monkeypatch.setattr(app_mod, "chat_stream", fake_stream)
    with TestClient(app_mod.app) as c:
        reg = c.post("/auth/register", json={"username": "tester", "password": "password123"})
        assert reg.status_code == 201
        yield c


@pytest.fixture()
def doc_client(monkeypatch, tmp_path):
    import images as images_mod
    import ingest as ingest_mod
    from ingest import ingest_pdf as _ingest_pdf  # noqa: F401
    from rag import Retriever
    from store import DocumentStore
    from tests.helpers import FakeEmbedModel

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="shared_api_chunks", registry_path=":memory:")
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
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "回答 [mini.pdf 第1页]")
    monkeypatch.setattr(app_mod, "chat_stream", lambda prompt: iter(["回答"]))
    with TestClient(app_mod.app) as c:
        reg = c.post("/auth/register", json={"username": "tester", "password": "password123"})
        assert reg.status_code == 201
        yield c
