import pytest
from fastapi.testclient import TestClient

import app as app_mod
import images
import ingest
import rewrite
from auth import UserStore
from conversation import ConversationStore
from ingest import ingest_pdf
from llm import LLMError
from rag import Retriever
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf, make_pdf_with_image


class FakeRetriever:
    chunks = [{"page": 201, "text": "T-081"}, {"page": 200, "text": "T-081 续"}]

    def __init__(self, *args, **kwargs):
        pass

    def search(self, question, doc_id=None, owner_id=None):
        return [
            {"page": 201, "text": "T-081 非预瞄位", "score": 0.8122, "doc_id": "anubis", "filename": "anubis.pdf",
             "excerpt": "T-081 非预瞄位", "excerpt_start": 0, "excerpt_end": 8},
            {"page": 200, "text": "T-081 续", "score": 0.8041, "doc_id": "anubis", "filename": "anubis.pdf",
             "excerpt": "T-081 续", "excerpt_start": 0, "excerpt_end": 6},
        ]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(app_mod, "Retriever", FakeRetriever)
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
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ingest, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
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
    monkeypatch.setattr(app_mod, "ConversationStore", lambda: ConversationStore(":memory:"))
    monkeypatch.setattr(app_mod, "UserStore", lambda: UserStore(":memory:"))
    monkeypatch.setattr(app_mod.settings, "upload_watch_interval", 0)
    monkeypatch.setattr(app_mod.settings, "metrics_db", ":memory:")
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "这是回答 [mini.pdf 第1页]")

    def fake_stream(prompt):
        yield "流式"

    monkeypatch.setattr(app_mod, "chat_stream", fake_stream)
    with TestClient(app_mod.app) as c:
        reg = c.post("/auth/register", json={"username": "tester", "password": "password123"})
        assert reg.status_code == 201
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": 2, "page_chunks": 2, "entries": 0}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache"
    assert "docqa" in r.text


def test_request_id_echo_and_generated(client):
    r = client.get("/health", headers={"X-Request-ID": "req-abc-123"})
    assert r.headers["x-request-id"] == "req-abc-123"
    r2 = client.get("/health")
    assert len(r2.headers["x-request-id"]) == 12


def test_ready_ok_and_failure(doc_client, monkeypatch):
    r = doc_client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"

    def broken_ping():
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(app_mod.retriever.store, "ping", broken_ping)
    r = doc_client.get("/ready")
    assert r.status_code == 503
    assert r.json()["detail"]["status"] == "not_ready"


def test_metrics_endpoint(client):
    client.post("/ask", json={"question": "T-081 讲了什么？"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "docqa_requests_total" in body
    assert 'path="/ask"' in body
    assert "docqa_chunks 2" in body
    assert "docqa_uptime_seconds" in body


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


def test_page_images_endpoints(doc_client, tmp_path):
    uploads = tmp_path / "uploads"
    data = make_pdf_with_image("CT-001 sample", size=(320, 180))
    store = app_mod.retriever.store
    owner_id = doc_client.get("/auth/me").json()["id"]
    ingest_pdf(data, "img.pdf", "imgdoc", store, FakeEmbedModel(), save_file=False, owner_id=owner_id)
    (uploads / "imgdoc.pdf").write_bytes(data)
    app_mod.retriever.refresh()

    r = doc_client.get("/documents/imgdoc/pages/1/images")
    assert r.status_code == 200
    payload = r.json()
    assert payload["doc_id"] == "imgdoc" and payload["page"] == 1
    assert len(payload["images"]) == 1
    meta = payload["images"][0]
    assert meta["width"] == 320 and meta["height"] == 180
    assert meta["url"] == "/documents/imgdoc/pages/1/images/0"
    assert meta["thumb_url"] == "/documents/imgdoc/pages/1/images/0?variant=thumb"

    img = doc_client.get(meta["url"])
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/jpeg"
    assert img.content[:2] == b"\xff\xd8"
    assert "max-age=3600" in img.headers.get("cache-control", "")
    thumb = doc_client.get(meta["thumb_url"])
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"
    assert thumb.content[:4] == b"RIFF" and b"WEBP" in thumb.content[:16]
    assert len(thumb.content) < len(img.content)

    assert doc_client.get("/documents/imgdoc/pages/1/images/9").status_code == 404
    assert doc_client.get("/documents/imgdoc/pages/1/images/0?variant=bad").status_code == 400
    assert doc_client.get("/documents/imgdoc/pages/2/images").json()["images"] == []
    assert doc_client.get("/documents/no-such/pages/1/images").status_code == 404


def test_documents_upload_list_ask_delete(doc_client, tmp_path, monkeypatch):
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
    assert "CT-001" in src["excerpt"]
    assert src["score"] == src["fusion_score"] and src["rerank_score"] is None
    assert src["vector_score"] >= 1.0
    assert src["pages"] == [1] and src["entry_code"] == "CT-001"
    assert src["entry_title"].startswith("CT-001")
    full_text = "CT-001 Pistol Navi clear A"
    assert src["excerpt"] == full_text[src["excerpt_start"] : src["excerpt_end"]]

    page = doc_client.get(f"/documents/{doc_id}/pages/1")
    assert page.status_code == 200
    assert page.json()["text"] == full_text and page.json()["filename"] == "mini.pdf"
    assert doc_client.get(f"/documents/{doc_id}/pages/99").status_code == 404
    assert doc_client.get("/documents/no-such/pages/1").status_code == 404

    r = doc_client.post("/ask", json={"question": "CT-001 是什么？", "doc_id": doc_id})
    assert r.status_code == 200
    assert r.json()["sources"][0]["doc_id"] == doc_id

    r = doc_client.post("/ask", json={"question": "ping", "doc_id": "no-such-doc"})
    assert r.status_code == 404

    # 重复上传同一内容 -> 409
    r = doc_client.post("/documents", files={"file": ("mini-copy.pdf", pdf, "application/pdf")})
    assert r.status_code == 409

    # 非 PDF / 空文件 / 伪 PDF -> 400
    assert doc_client.post("/documents", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 400
    assert doc_client.post("/documents", files={"file": ("empty.pdf", b"", "application/pdf")}).status_code == 400
    assert doc_client.post("/documents", files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")}).status_code == 400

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


def test_session_rename_endpoint(client):
    sid = client.post("/sessions").json()["id"]
    r = client.patch(f"/sessions/{sid}", json={"title": "  我的 会话  "})
    assert r.status_code == 200 and r.json()["title"] == "我的 会话"
    assert client.get("/sessions").json()["sessions"][0]["title"] == "我的 会话"
    assert client.patch(f"/sessions/{sid}", json={"title": "   "}).status_code == 400
    assert client.patch(f"/sessions/{sid}", json={"title": "x" * 61}).status_code == 422
    assert client.patch("/sessions/no-such", json={"title": "x"}).status_code == 404


def test_sessions_crud(client):
    assert client.get("/sessions").json() == {"sessions": []}
    r = client.post("/sessions")
    assert r.status_code == 201
    sid = r.json()["id"]
    assert r.json()["title"] == "新对话"
    assert [s["id"] for s in client.get("/sessions").json()["sessions"]] == [sid]
    assert client.get("/sessions/no-such/messages").status_code == 404
    assert client.delete("/sessions/no-such").status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.get("/sessions").json() == {"sessions": []}


def test_stateless_ask_does_not_create_session(client):
    r = client.post("/ask", json={"question": "T-081 讲了什么？"})
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] is None and body["rewritten_query"] is None
    assert body["sources"][0]["excerpt"] == "T-081 非预瞄位"
    assert client.get("/sessions").json() == {"sessions": []}


def test_ask_with_session_rewrites_and_saves_messages(client, monkeypatch):
    sid = client.post("/sessions").json()["id"]
    calls = []

    def fake_rewrite(question, history):
        calls.append((question, history))
        return "CT-001 属于哪一方？"

    monkeypatch.setattr(app_mod, "rewrite_question", fake_rewrite)

    # 第一轮无历史：不调用改写，直接检索原问题并落库
    r1 = client.post("/ask", json={"question": "CT-001 的战术名称是什么？", "session_id": sid})
    assert r1.status_code == 200
    assert calls == []
    assert r1.json()["rewritten_query"] == "CT-001 的战术名称是什么？"
    assert r1.json()["session_id"] == sid

    # 第二轮有历史：调用改写，用改写后的问题检索，user 消息记录改写结果
    r2 = client.post("/ask", json={"question": "它属于哪一方？", "session_id": sid})
    assert r2.status_code == 200
    assert len(calls) == 1
    assert calls[0][0] == "它属于哪一方？"
    assert [m["role"] for m in calls[0][1]] == ["user", "assistant"]
    assert r2.json()["rewritten_query"] == "CT-001 属于哪一方？"

    data = client.get(f"/sessions/{sid}/messages").json()
    assert data["session"]["title"] == "CT-001 的战术名称是什么？"
    msgs = data["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == "它属于哪一方？"
    assert msgs[2]["rewritten_query"] == "CT-001 属于哪一方？"
    assert msgs[3]["content"].startswith("这是回答")
    assert msgs[3]["sources"][0]["page"] == 201
    assert msgs[3]["sources"][0]["excerpt"] == "T-081 非预瞄位"
    assert msgs[3]["sources"][0]["filename"] == "anubis.pdf"


def test_ask_unknown_session_404(client):
    r = client.post("/ask", json={"question": "T-081", "session_id": "no-such"})
    assert r.status_code == 404
    with client.stream("POST", "/ask/stream", json={"question": "T-081", "session_id": "no-such"}) as r:
        assert r.status_code == 404


def test_stream_with_session_emits_query_and_saves(client, monkeypatch):
    sid = client.post("/sessions").json()["id"]
    # 先完成一轮，形成可供改写使用的历史
    assert client.post("/ask", json={"question": "T-081 讲了什么？", "session_id": sid}).status_code == 200
    monkeypatch.setattr(app_mod, "rewrite_question", lambda q, h: "T-081 续页讲了什么？")
    with client.stream("POST", "/ask/stream", json={"question": "那续页呢？", "session_id": sid}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "event: query" in body
    assert '"rewritten_query": "T-081 续页讲了什么？"' in body
    assert "event: sources" in body
    assert '"excerpt": "T-081 非预瞄位"' in body
    assert "event: done" in body
    msgs = client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == "那续页呢？"
    assert msgs[2]["rewritten_query"] == "T-081 续页讲了什么？"
    assert msgs[3]["content"] == "这是流式回答"
    assert msgs[3]["sources"][0]["page"] == 201
    assert len(msgs[3]["sources"]) == 2


def test_lifespan_closes_retriever_and_conversation_store(monkeypatch):
    closed = []

    class ClosingRetriever:
        chunks = []

        def close(self):
            closed.append("retriever")

    class ClosingConversations:
        def close(self):
            closed.append("conversations")

    monkeypatch.setattr(app_mod, "Retriever", ClosingRetriever)
    monkeypatch.setattr(app_mod, "ConversationStore", ClosingConversations)
    monkeypatch.setattr(app_mod, "UserStore", lambda: UserStore(":memory:"))
    monkeypatch.setattr(app_mod.settings, "upload_watch_interval", 0)
    monkeypatch.setattr(app_mod.settings, "metrics_db", ":memory:")
    with TestClient(app_mod.app):
        pass
    assert closed == ["retriever", "conversations"]


def test_stream_unexpected_exception_emits_safe_error(client, monkeypatch):
    def broken(prompt):
        raise RuntimeError("internal secret detail")
        yield ""

    monkeypatch.setattr(app_mod, "chat_stream", broken)
    with client.stream("POST", "/ask/stream", json={"question": "ping"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "event: error" in body
    assert "内部错误" in body
    assert "secret detail" not in body
    assert "event: done" not in body


def test_stream_error_with_session_does_not_save(client, monkeypatch):
    sid = client.post("/sessions").json()["id"]

    def broken(prompt):
        raise LLMError("流中断")
        yield ""

    monkeypatch.setattr(app_mod, "chat_stream", broken)
    with client.stream("POST", "/ask/stream", json={"question": "ping", "session_id": sid}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "event: error" in body
    assert client.get(f"/sessions/{sid}/messages").json()["messages"] == []


def test_real_rewrite_call_on_followup_and_fallback(client, monkeypatch):
    """不 mock app.rewrite_question，真实走 rewrite.rewrite_question -> rewrite.chat。"""
    sid = client.post("/sessions").json()["id"]
    rewrite_calls = []
    searched = []
    answer_prompts = []
    orig_search = app_mod.retriever.search
    orig_chat = app_mod.chat

    def spy_search(question, doc_id=None, owner_id=None):
        searched.append((question, doc_id))
        return orig_search(question, doc_id, owner_id)

    def spy_chat(prompt):
        answer_prompts.append(prompt)
        return orig_chat(prompt)

    monkeypatch.setattr(app_mod.retriever, "search", spy_search)
    monkeypatch.setattr(app_mod, "chat", spy_chat)

    def fake_rewrite_chat(prompt):
        rewrite_calls.append(prompt)
        if len(rewrite_calls) == 1:
            return "```\n改写后的问题：CT-001 属于哪一方？\n```"
        raise LLMError("改写超时")

    monkeypatch.setattr(rewrite, "chat", fake_rewrite_chat)

    # 第一轮：无历史，不调用改写 LLM，直接用原问题检索
    r1 = client.post("/ask", json={"question": "CT-001 的战术名称是什么？", "session_id": sid})
    assert r1.status_code == 200
    assert rewrite_calls == []
    assert r1.json()["rewritten_query"] == "CT-001 的战术名称是什么？"
    assert searched[-1] == ("CT-001 的战术名称是什么？", None)

    # 第二轮：真实改写调用 1 次；Prompt 含历史与原问题；清洗后的问题用于检索/回答/落库
    r2 = client.post("/ask", json={"question": "它属于哪一方？", "session_id": sid})
    assert r2.status_code == 200
    assert len(rewrite_calls) == 1
    assert "CT-001 的战术名称是什么？" in rewrite_calls[0]
    assert "它属于哪一方？" in rewrite_calls[0]
    assert "改写后的问题" in rewrite_calls[0]
    rewritten = "CT-001 属于哪一方？"
    assert r2.json()["rewritten_query"] == rewritten
    assert searched[-1] == (rewritten, None)
    assert f"问题：{rewritten}" in answer_prompts[-1]
    msgs = client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert len(msgs) == 4
    assert msgs[2]["content"] == "它属于哪一方？"
    assert msgs[2]["rewritten_query"] == rewritten

    # 第三轮：改写 LLMError 自动回退原问题，不返回 502，仍正常检索并落库
    r3 = client.post("/ask", json={"question": "那下一轮呢？", "session_id": sid})
    assert r3.status_code == 200
    assert len(rewrite_calls) == 2
    assert r3.json()["rewritten_query"] == "那下一轮呢？"
    assert searched[-1] == ("那下一轮呢？", None)
    msgs = client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert len(msgs) == 6
    assert msgs[4]["content"] == "那下一轮呢？"
    assert msgs[4]["rewritten_query"] == "那下一轮呢？"


def test_stream_real_rewrite_call(client, monkeypatch):
    """流式路径同样真实走 rewrite 调用，并把改写后的问题写入 query 事件与检索。"""
    sid = client.post("/sessions").json()["id"]
    assert client.post("/ask", json={"question": "T-081 讲了什么？", "session_id": sid}).status_code == 200

    rewrite_calls = []
    searched = []
    orig_search = app_mod.retriever.search

    def spy_search(question, doc_id=None, owner_id=None):
        searched.append((question, doc_id))
        return orig_search(question, doc_id, owner_id)

    def fake_rewrite_chat(prompt):
        rewrite_calls.append(prompt)
        return "改写后的问题是：T-081 续页讲了什么？\n补充解释：无"

    monkeypatch.setattr(app_mod.retriever, "search", spy_search)
    monkeypatch.setattr(rewrite, "chat", fake_rewrite_chat)

    with client.stream("POST", "/ask/stream", json={"question": "那续页呢？", "session_id": sid}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert len(rewrite_calls) == 1
    assert "那续页呢？" in rewrite_calls[0] and "T-081 讲了什么？" in rewrite_calls[0]
    rewritten = "T-081 续页讲了什么？"
    assert f'"rewritten_query": "{rewritten}"' in body
    assert searched[-1] == (rewritten, None)
    assert "event: done" in body
    msgs = client.get(f"/sessions/{sid}/messages").json()["messages"]
    assert len(msgs) == 4
    assert msgs[2]["rewritten_query"] == rewritten
    assert msgs[3]["content"] == "这是流式回答"


def test_stream_disconnect_midway_stops_and_does_not_save(monkeypatch):
    import asyncio

    conv = ConversationStore(":memory:")
    sid = conv.create_session()["id"]
    monkeypatch.setattr(app_mod, "conversations", conv)

    def fake_stream(prompt):
        yield "第一段"
        yield "第二段"
        yield "第三段"

    monkeypatch.setattr(app_mod, "chat_stream", fake_stream)

    class FakeRequest:
        def __init__(self, disconnect_at: int) -> None:
            self.checks = 0
            self.disconnect_at = disconnect_at

        async def is_disconnected(self) -> bool:
            self.checks += 1
            return self.checks >= self.disconnect_at

    async def collect(req_obj):
        req = app_mod.AskRequest(question="Q", session_id=sid, doc_id="anubis")
        return [chunk async for chunk in app_mod.stream_answer_events(req_obj, req, "Q", [], "prompt")]

    events = asyncio.run(collect(FakeRequest(2)))
    assert any("第一段" in e for e in events)
    assert not any("第二段" in e for e in events)
    assert not any("event: done" in e for e in events)
    assert conv.list_messages(sid) == []
    conv.close()


def test_stream_disconnect_after_last_chunk_skips_save(monkeypatch):
    import asyncio

    conv = ConversationStore(":memory:")
    sid = conv.create_session()["id"]
    monkeypatch.setattr(app_mod, "conversations", conv)

    def fake_stream(prompt):
        yield "A"
        yield "B"

    monkeypatch.setattr(app_mod, "chat_stream", fake_stream)

    class FakeRequest:
        def __init__(self) -> None:
            self.checks = 0

        async def is_disconnected(self) -> bool:
            self.checks += 1
            # 3 次循环检查后生成结束，第 4 次（落库前）返回已断开
            return self.checks >= 4

    async def collect():
        req = app_mod.AskRequest(question="Q", session_id=sid, doc_id="anubis")
        return [chunk async for chunk in app_mod.stream_answer_events(FakeRequest(), req, "Q", [], "prompt")]

    events = asyncio.run(collect())
    assert any('"delta": "A"' in e for e in events) and any('"delta": "B"' in e for e in events)
    assert not any("event: done" in e for e in events)
    assert conv.list_messages(sid) == []
    conv.close()
