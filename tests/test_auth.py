import pytest
from fastapi.testclient import TestClient

import app as app_mod
import images
import ingest
from auth import MAX_LOGIN_FAILURES, RateLimiter, UserStore, hash_password, verify_password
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
        assert reopened.schema_version() == 4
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


def test_login_failures_lockout_and_unlock(tmp_path, monkeypatch):
    import auth as auth_mod

    store = UserStore(str(tmp_path / "users.sqlite"))
    try:
        user, _ = store.register("alice", "password123")
        for _ in range(MAX_LOGIN_FAILURES - 1):
            assert store.authenticate("alice", "bad-password") is None
            assert store.login_lock_remaining("alice") == 0
        # 第 MAX_LOGIN_FAILURES 次失败触发锁定
        assert store.authenticate("alice", "bad-password") is None
        assert store.login_lock_remaining("alice") > 0
        assert store.authenticate("alice", "password123") is None
        # 锁定过期后可再次登录并清零计数
        real_now = auth_mod.time.time
        monkeypatch.setattr(auth_mod.time, "time", lambda: real_now() + 3600)
        assert store.authenticate("alice", "password123")["id"] == user["id"]
        assert store.login_lock_remaining("alice") == 0
    finally:
        store.close()


def test_rate_limiter_window():
    limiter = RateLimiter(2, 10)
    assert limiter.allow("a", now=100.0) is True
    assert limiter.allow("a", now=101.0) is True
    assert limiter.allow("a", now=102.0) is False
    assert limiter.allow("b", now=102.0) is True
    assert limiter.allow("a", now=111.0) is True
    limiter.reset()
    assert limiter.allow("a", now=111.0) is True


def test_password_change_reset_role_and_delete(tmp_path):
    store = UserStore(str(tmp_path / "users.sqlite"))
    try:
        admin, _ = store.register("alice", "password123")
        bob, _ = store.register("bob", "password456")
        old_token = store.issue_token(bob)
        try:
            store.change_password(bob["id"], "wrong-old", "newpass123")
            raise AssertionError("应拒绝错误的当前密码")
        except ValueError as exc:
            assert "当前密码" in str(exc)
        updated = store.change_password(bob["id"], "password456", "newpass123")
        assert updated["token_version"] == bob["token_version"] + 1
        assert store.verify_token(old_token) is None
        assert store.authenticate("bob", "password456") is None
        assert store.authenticate("bob", "newpass123")["id"] == bob["id"]

        reset_user, temp_pwd = store.reset_password(bob["id"])
        assert len(temp_pwd) >= 8
        assert store.verify_token(store.issue_token(reset_user)) is not None
        assert store.authenticate("bob", temp_pwd)["id"] == bob["id"]

        # 最后一个管理员不能降级或删除
        try:
            store.set_role(admin["id"], "user")
            raise AssertionError("应拒绝降级最后一个管理员")
        except ValueError as exc:
            assert "最后一个管理员" in str(exc)
        try:
            store.delete_user(admin["id"])
            raise AssertionError("应拒绝删除最后一个管理员")
        except ValueError as exc:
            assert "最后一个管理员" in str(exc)
        promoted = store.set_role(bob["id"], "admin")
        assert promoted["role"] == "admin"
        assert store.delete_user(admin["id"]) is True
        assert store.get_user(admin["id"]) is None
    finally:
        store.close()


def test_api_lockout_change_password_and_admin(secure_client):
    c = secure_client
    admin_token, admin = _register(c, "alice")
    ha = {"Authorization": f"Bearer {admin_token}"}
    c.post("/auth/logout", headers=ha)

    # 连续失败触发锁定（第 5 次返回 429，之后正确密码也被拒）
    for i in range(MAX_LOGIN_FAILURES - 1):
        r = c.post("/auth/login", json={"username": "alice", "password": "wrong-pass"})
        assert r.status_code == 401, (i, r.text)
    r5 = c.post("/auth/login", json={"username": "alice", "password": "wrong-pass"})
    assert r5.status_code == 429 and "Retry-After" in r5.headers
    r_ok = c.post("/auth/login", json={"username": "alice", "password": "password123"})
    assert r_ok.status_code == 429

    # 解锁测试用独立用户，避免等待锁定期
    bob_token, bob = _register(c, "bob")
    hb = {"Authorization": f"Bearer {bob_token}"}
    assert c.get("/admin/users", headers=hb).status_code == 403
    assert c.post("/auth/password", json={"old_password": "bad", "new_password": "newpass123"}, headers=hb).status_code == 400
    changed = c.post(
        "/auth/password",
        json={"old_password": "password123", "new_password": "newpass123"},
        headers=hb,
    )
    assert changed.status_code == 200
    new_token = changed.json()["token"]
    assert c.get("/auth/me", headers=hb).status_code == 401  # 旧令牌已吊销
    hb2 = {"Authorization": f"Bearer {new_token}"}
    assert c.get("/auth/me", headers=hb2).json()["username"] == "bob"
    assert c.post("/auth/login", json={"username": "bob", "password": "password123"}).status_code == 401
    assert c.post("/auth/login", json={"username": "bob", "password": "newpass123"}).status_code == 200

    # 另一个管理员登录后执行用户管理
    # 直接通过 store 创建新管理员避免受 alice 锁定影响
    app_mod.users.set_role(admin["id"], "admin")
    carol, _ = app_mod.users.register("carol", "password789", role="admin")
    c.cookies.clear()
    login_admin = c.post("/auth/login", json={"username": "carol", "password": "password789"})
    assert login_admin.status_code == 200
    hc = {"Authorization": f"Bearer {login_admin.json()['token']}"}
    users_list = c.get("/admin/users", headers=hc).json()["users"]
    assert {u["username"] for u in users_list} == {"alice", "bob", "carol"}

    created = c.post("/admin/users", json={"username": "dave", "password": "password000", "role": "user"}, headers=hc)
    assert created.status_code == 201
    dave = created.json()
    assert c.post("/admin/users", json={"username": "dave", "password": "password000"}, headers=hc).status_code == 409
    promoted = c.patch(f"/admin/users/{dave['id']}/role", json={"role": "admin"}, headers=hc)
    assert promoted.status_code == 200 and promoted.json()["role"] == "admin"
    assert c.patch(f"/admin/users/{dave['id']}/role", json={"role": "owner"}, headers=hc).status_code == 422
    reset = c.post(f"/admin/users/{dave['id']}/reset-password", json={}, headers=hc)
    assert reset.status_code == 200 and len(reset.json()["password"]) >= 8
    assert c.post("/auth/login", json={"username": "dave", "password": reset.json()["password"]}).status_code == 200
    assert c.delete(f"/admin/users/{carol['id']}", headers=hc).status_code == 400  # 不能删除自己
    assert c.delete(f"/admin/users/{dave['id']}", headers=hc).status_code == 204
    assert c.get("/admin/users", headers={"Authorization": "Bearer bad"}).status_code == 401


def test_user_store_migrates_v1_schema(tmp_path):
    import sqlite3

    from auth import hash_password

    db_path = tmp_path / "legacy_users.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE schema_meta (component TEXT PRIMARY KEY, version INTEGER NOT NULL)"
    )
    conn.execute("INSERT INTO schema_meta VALUES ('user_store', 1)")
    conn.execute(
        "CREATE TABLE users (id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE, "
        "password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO users VALUES ('u1', 'legacy', ?, 'admin', '2026-12-18T00:00:00+00:00')",
        (hash_password("password123"),),
    )
    conn.commit()
    conn.close()
    store = UserStore(str(db_path))
    try:
        assert store.schema_version() == 4
        user = store.authenticate("legacy", "password123")
        assert user is not None and user["token_version"] == 0
        token = store.issue_token(user)
        assert store.verify_token(token)["id"] == "u1"
    finally:
        store.close()


def test_admin_delete_user_cascades_documents_and_sessions(secure_client):
    c = secure_client
    admin_token, admin = _register(c, "root")
    ha = {"Authorization": f"Bearer {admin_token}"}
    dave_token, dave = _register(c, "dave")
    hd = {"Authorization": f"Bearer {dave_token}"}
    pdf = make_pdf("CT-001 dave doc")
    upload = c.post("/documents", files={"file": ("dave.pdf", pdf, "application/pdf")}, headers=hd)
    assert upload.status_code == 201
    doc_id = upload.json()["id"]
    sess = c.post("/sessions", headers=hd).json()
    assert app_mod.retriever.store.get_document(doc_id, owner_id=dave["id"]) is not None

    assert c.delete(f"/admin/users/{admin['id']}", headers=ha).status_code == 400
    assert c.delete(f"/admin/users/{dave['id']}", headers=ha).status_code == 204
    assert app_mod.retriever.store.get_document(doc_id, owner_id=dave["id"]) is None
    assert app_mod.retriever.store.list_documents(owner_id=dave["id"]) == []
    assert app_mod.conversations.list_sessions(owner_id=dave["id"]) == []
    assert c.get("/auth/me", headers=hd).status_code == 401
    assert c.get(f"/sessions/{sess['id']}/messages", headers=hd).status_code == 401
    assert any(u["id"] == admin["id"] for u in app_mod.users.list_users())


def test_admin_disable_user_and_audit_log(secure_client):
    c = secure_client
    admin_token, admin = _register(c, "root")
    ha = {"Authorization": f"Bearer {admin_token}"}
    bob_token, bob = _register(c, "bob")
    hb = {"Authorization": f"Bearer {bob_token}"}
    assert c.get("/auth/me", headers=hb).status_code == 200

    r = c.patch(f"/admin/users/{bob['id']}/disabled", json={"disabled": True}, headers=ha)
    assert r.status_code == 200 and r.json()["disabled"] is True
    assert c.get("/auth/me", headers=hb).status_code == 401
    assert c.post("/auth/login", json={"username": "bob", "password": "password123"}).status_code == 401
    assert c.patch(f"/admin/users/{admin['id']}/disabled", json={"disabled": True}, headers=ha).status_code == 400

    r2 = c.patch(f"/admin/users/{bob['id']}/disabled", json={"disabled": False}, headers=ha)
    assert r2.status_code == 200 and r2.json()["disabled"] is False
    login = c.post("/auth/login", json={"username": "bob", "password": "password123"})
    assert login.status_code == 200
    hb2 = {"Authorization": f"Bearer {login.json()['token']}"}

    audit = c.get("/admin/audit", headers=ha)
    assert audit.status_code == 200
    events = [item["event"] for item in audit.json()["items"]]
    assert "register" in events and "admin_set_disabled" in events
    assert c.get("/admin/audit", headers=hb2).status_code == 403


def test_audit_records_login_password_and_admin_actions(secure_client):
    c = secure_client
    admin_token, admin = _register(c, "root")
    ha = {"Authorization": f"Bearer {admin_token}"}
    c.post("/auth/logout", headers=ha)
    c.post("/auth/login", json={"username": "root", "password": "wrong-pass"})
    login = c.post("/auth/login", json={"username": "root", "password": "password123"})
    assert login.status_code == 200
    new_token = login.json()["token"]
    hnew = {"Authorization": f"Bearer {new_token}"}
    changed = c.post(
        "/auth/password",
        json={"old_password": "password123", "new_password": "password456"},
        headers=hnew,
    )
    assert changed.status_code == 200
    h2 = {"Authorization": f"Bearer {changed.json()['token']}"}
    created = c.post(
        "/admin/users",
        json={"username": "audituser", "password": "password123", "role": "user"},
        headers=h2,
    )
    assert created.status_code == 201
    target = created.json()
    reset = c.post(f"/admin/users/{target['id']}/reset-password", json={}, headers=h2)
    assert reset.status_code == 200
    assert c.delete(f"/admin/users/{target['id']}", headers=h2).status_code == 204
    events = [item["event"] for item in app_mod.users.list_audit(500)]
    for expected in (
        "register", "logout", "login_failed", "login_success", "password_changed",
        "admin_create_user", "admin_reset_password", "admin_delete_user",
    ):
        assert expected in events


def test_csrf_protection_blocks_cross_origin_cookie_writes(secure_client):
    c = secure_client
    token, _ = _register(c, "csrfuser")
    assert c.post("/sessions").status_code == 201
    assert c.post("/sessions", headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.post("/sessions", headers={"Origin": "http://testserver"}).status_code == 201
    assert c.post("/sessions", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    # Bearer 请求不受 Cookie CSRF 限制
    r = c.post(
        "/sessions",
        headers={"Authorization": f"Bearer {token}", "Origin": "http://evil.example"},
    )
    assert r.status_code == 201

