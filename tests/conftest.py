"""共享测试夹具（API TestClient，含登录用户与假检索/LLM）。"""

import pytest
from fastapi.testclient import TestClient

import app as app_mod
from auth import UserStore
from conversation import ConversationStore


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
