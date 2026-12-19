import pytest
from fastapi.testclient import TestClient

import app as app_mod
import images
import ingest
from auth import UserStore, hash_password, verify_password
from conversation import ConversationStore
from ingest import ingest_pdf
from rag import Retriever
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf


def test_password_hash_and_user_store_lifecycle(tmp_path):
    stored = hash_password("correct horse battery")
    assert stored.startswith("pbkdf2_sha256$")
    assert "correct horse battery" not in stored
    assert verify_password("correct horse battery", stored) is True
    assert verify_password("wrong", stored) is False
    assert verify_password("x", "malformed") is False

    db = tmp_path / "users.sqlite"
    store = UserStore(str(db))
    try:
        alice, first = store.register("Alice", "password123")
        assert first is True and alice["role"] == "admin"
        bob, first_b = store.register("bob", "password456")
        assert first_b is False and bob["role"] == "user"
        assert store.count_users() == 2
        assert store.get_by_username("ALICE")["id"] == alice["id"]
        assert store.get_user(alice["id"])["username"] == "Alice"
        assert store.first_admin()["id"] == alice["id"]
        assert store.authenticate("alice", "password123")["id"] == alice["id"]
        assert store.authenticate("alice", "wrong") is None
        assert store.authenticate("missing", "password123") is None

        token = store.issue_token(alice)
        assert store.verify_token(token)["id"] == alice["id"]
        assert store.verify_token(token + "x") is None
        assert store.verify_token("garbage") is None
        assert store.verify_token(store.issue_token(alice, ttl_seconds=-1)) is None

        with pytest.raises(ValueError, match="已存在"):
            store.register("alice", "password999")
        with pytest.raises(ValueError, match="用户名"):
            store.register("a", "password123")
        with pytest.raises(ValueError, match="密码"):
            store.register("carol", "short")
        assert store.ping() is True
    finally:
        store.close()

    reopened = UserStore(str(db))
    try:
        assert reopened.authenticate("alice", "password123") is not None
        assert reopened.schema_version() == 1
    finally:
        reopened.close()


@pytest.fixture()
def secure_retriever(monkeypatch, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ingest, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="secure_chunks", registry_path=":memory:")
    retriever = Retriever.__new__(Retriever)
    retriever.store = store
    retriever.model = FakeEmbedModel()
    retriever.top_k = 4
    retriever.dense_top_n = 20
    retriever.rerank_top_n = 15
    retriever.reranker = None
    retriever._epoch = None
    retriever.refresh()
    return retriever


@pytest.fixture()
def secure_client(monkeypatch, secure_retriever):
    monkeypatch.setattr(app_mod, "Retriever", lambda *a, **k: secure_retriever)
    monkeypatch.setattr(app_mod, "ConversationStore", lambda: ConversationStore(":memory:"))
    monkeypatch.setattr(app_mod, "UserStore", lambda: UserStore(":memory:"))
    monkeypatch.setattr(app_mod.settings, "upload_watch_interval", 0)
    monkeypatch.setattr(app_mod.settings, "metrics_db", ":memory:")
    monkeypatch.setattr(app_mod, "chat", lambda prompt: "这是回答 [mini.pdf 第1页]")
    monkeypatch.setattr(app_mod, "chat_stream", lambda prompt: iter(["流式回答"]))
    with TestClient(app_mod.app) as c:
        yield c


def _register(c: TestClient, username: str, password: str = "password123") -> tuple[str, dict]:
    r = c.post("/auth/register", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    body = r.json()
    return body["token"], body["user"]


def test_auth_required_and_register_login_logout(secure_client, monkeypatch):
    c = secure_client
    for path in ("/documents", "/sessions", "/auth/me"):
        assert c.get(path).status_code == 401
    assert c.post("/ask", json={"question": "hi"}).status_code == 401
    assert c.get("/health").status_code == 200 and c.get("/metrics").status_code == 200

    r = c.post("/auth/register", json={"username": "alice", "password": "password123"})
    assert r.status_code == 201
    body = r.json()
    assert body["user"]["role"] == "admin" and body["token"]
    assert "docqa_token" in c.cookies
    assert c.get("/auth/me").json()["username"] == "alice"
    assert c.post("/auth/register", json={"username": "alice", "password": "password123"}).status_code == 409
    assert c.post("/auth/register", json={"username": "x", "password": "password123"}).status_code == 400
    assert c.post("/auth/register", json={"username": "bob", "password": "short"}).status_code == 400

    assert c.post("/auth/logout").status_code == 200
    assert c.get("/documents").status_code == 401
    assert c.post("/auth/login", json={"username": "alice", "password": "wrongpass"}).status_code == 401
    login = c.post("/auth/login", json={"username": "ALICE", "password": "password123"})
    assert login.status_code == 200 and login.json()["user"]["username"] == "alice"

    # Bearer token 同样可用（适合脚本/客户端）
    token = login.json()["token"]
    c.cookies.clear()
    assert c.get("/documents", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert c.get("/documents", headers={"Authorization": "Bearer bad"}).status_code == 401

    monkeypatch.setattr(app_mod.settings, "allow_registration", False)
    assert c.post("/auth/register", json={"username": "carol", "password": "password123"}).status_code == 403


def test_first_user_claims_legacy_documents_and_sessions(secure_client):
    c = secure_client
    store = app_mod.retriever.store
    data = make_pdf("CT-001 legacy doc")
    ingest_pdf(data, "legacy.pdf", "legacydoc", store, FakeEmbedModel(), save_file=False)
    app_mod.retriever.refresh()
    sid = app_mod.conversations.create_session("旧会话")["id"]
    assert store.get_document("legacydoc")["owner_id"] == "legacy"

    token, user = _register(c, "owner")
    headers = {"Authorization": f"Bearer {token}"}
    docs = c.get("/documents", headers=headers).json()["documents"]
    assert [d["id"] for d in docs] == ["legacydoc"]
    sessions = c.get("/sessions", headers=headers).json()["sessions"]
    assert [s["id"] for s in sessions] == [sid]
    assert store.get_document("legacydoc")["owner_id"] == user["id"]


def test_multi_user_document_and_session_isolation(secure_client):
    c = secure_client
    token_a, user_a = _register(c, "alice")
    token_b, user_b = _register(c, "bob")
    ha = {"Authorization": f"Bearer {token_a}"}
    hb = {"Authorization": f"Bearer {token_b}"}

    pdf_a = make_pdf("CT-001 alpha secret")
    pdf_b = make_pdf("T-001 beta secret")
    ra = c.post("/documents", files={"file": ("a.pdf", pdf_a, "application/pdf")}, headers=ha)
    rb = c.post("/documents", files={"file": ("b.pdf", pdf_b, "application/pdf")}, headers=hb)
    assert ra.status_code == 201 and rb.status_code == 201
    doc_a, doc_b = ra.json(), rb.json()

    assert [d["id"] for d in c.get("/documents", headers=ha).json()["documents"]] == [doc_a["id"]]
    assert [d["id"] for d in c.get("/documents", headers=hb).json()["documents"]] == [doc_b["id"]]

    # 跨用户访问文档/页面/图片/删除/指定文档提问均按不存在处理
    assert c.get(f"/documents/{doc_a['id']}/pages/1", headers=hb).status_code == 404
    assert c.get(f"/documents/{doc_a['id']}/pages/1/images", headers=hb).status_code == 404
    assert c.delete(f"/documents/{doc_a['id']}", headers=hb).status_code == 404
    assert c.post("/ask", json={"question": "CT-001", "doc_id": doc_a["id"]}, headers=hb).status_code == 404
    assert c.get("/documents", headers=ha).json()["documents"][0]["id"] == doc_a["id"]

    # 同内容不同用户可各自入库，doc_id 自动避让且互不可见
    ra2 = c.post("/documents", files={"file": ("a-copy.pdf", pdf_a, "application/pdf")}, headers=hb)
    assert ra2.status_code == 201
    dup_b = ra2.json()
    assert dup_b["id"] != doc_a["id"]
    assert sorted(d["id"] for d in c.get("/documents", headers=hb).json()["documents"]) == sorted(
        [doc_b["id"], dup_b["id"]]
    )
    assert c.get(f"/documents/{doc_a['id']}/pages/1", headers=ha).status_code == 200
    # 同一用户重复上传仍 409
    assert c.post("/documents", files={"file": ("a.pdf", pdf_a, "application/pdf")}, headers=ha).status_code == 409

    # 检索隔离：B 的提问只返回 B 自己的文档来源
    ans_b = c.post("/ask", json={"question": "CT-001"}, headers=hb)
    assert ans_b.status_code == 200
    assert ans_b.json()["sources"]
    assert all(s["doc_id"] != doc_a["id"] for s in ans_b.json()["sources"])

    # 会话隔离
    sa = c.post("/sessions", headers=ha).json()
    sb = c.post("/sessions", headers=hb).json()
    assert sa["id"] != sb["id"]
    assert c.post("/ask", json={"question": "hello", "session_id": sa["id"]}, headers=ha).status_code == 200
    assert [s["id"] for s in c.get("/sessions", headers=hb).json()["sessions"]] == [sb["id"]]
    assert c.get(f"/sessions/{sa['id']}/messages", headers=hb).status_code == 404
    assert c.patch(f"/sessions/{sa['id']}", json={"title": "hack"}, headers=hb).status_code == 404
    assert c.delete(f"/sessions/{sa['id']}", headers=hb).status_code == 404
    assert c.post("/ask", json={"question": "hi", "session_id": sa["id"]}, headers=hb).status_code == 404
    assert c.post(
        "/ask/stream", json={"question": "hi", "session_id": sa["id"]}, headers=hb
    ).status_code == 404
    assert len(c.get(f"/sessions/{sa['id']}/messages", headers=ha).json()["messages"]) == 2

    # 管理员同样看不到其他用户的私有文档
    assert [d["id"] for d in c.get("/documents", headers=ha).json()["documents"]] == [doc_a["id"]]
    assert user_a["role"] == "admin" and user_b["role"] == "user"


def test_auth_secret_file_persists_across_instances(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod.settings, "auth_secret", "")
    db = tmp_path / "registry.sqlite"
    first = UserStore(str(db))
    try:
        user, _ = first.register("owner", "password123")
        token = first.issue_token(user)
        assert (tmp_path / ".auth_secret").is_file()
    finally:
        first.close()
    second = UserStore(str(db))
    try:
        assert second.verify_token(token)["username"] == "owner"
        assert second.secret == (tmp_path / ".auth_secret").read_bytes().strip()
    finally:
        second.close()
