import time

import pytest

import totp as totp_mod
from auth import UserStore
from tests.helpers import make_pdf


def _token(c, username: str, password: str = "password123") -> str:
    r = c.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["token"]


def test_async_batch_upload_jobs(doc_client):
    c = doc_client
    files = [
        ("files", ("batch-a.pdf", make_pdf("CT-001 batch A"), "application/pdf")),
        ("files", ("batch-b.pdf", make_pdf("CT-002 batch B"), "application/pdf")),
    ]
    r = c.post("/documents/uploads", files=files)
    assert r.status_code == 202, r.text
    jobs = r.json()["jobs"]
    assert len(jobs) == 2
    ids = [j["id"] for j in jobs]
    deadline = time.time() + 10
    statuses = {}
    while time.time() < deadline:
        statuses = {j["id"]: c.get(f"/upload-jobs/{j['id']}").json()["status"] for j in jobs}
        if all(s in ("succeeded", "failed") for s in statuses.values()):
            break
        time.sleep(0.05)
    assert all(s == "succeeded" for s in statuses.values()), statuses
    docs = c.get("/documents").json()["documents"]
    assert {d["filename"] for d in docs} >= {"batch-a.pdf", "batch-b.pdf"}
    listed = c.get("/upload-jobs").json()["jobs"]
    assert {j["id"] for j in listed} >= set(ids)

    # 其他用户看不到任务
    c.post("/auth/register", json={"username": "bob", "password": "password123"})
    token_b = _token(c, "bob")
    hb = {"Authorization": f"Bearer {token_b}"}
    assert c.get(f"/upload-jobs/{ids[0]}", headers=hb).status_code == 404
    assert c.get("/upload-jobs", headers=hb).json()["jobs"] == []


def test_document_meta_share_access_and_replace(doc_client):
    c = doc_client
    owner_token = _token(c, "tester")
    ho = {"Authorization": f"Bearer {owner_token}"}
    r = c.post("/documents", files={"file": ("orig.pdf", make_pdf("CT-001 ORIGINAL"), "application/pdf")}, headers=ho)
    assert r.status_code == 201
    doc_id = r.json()["id"]

    upd = c.patch(
        f"/documents/{doc_id}",
        json={"filename": "renamed.pdf", "tags": ["pistol", "A区"], "folder": "训练"},
        headers=ho,
    )
    assert upd.status_code == 200
    body = upd.json()
    assert body["filename"] == "renamed.pdf" and body["tags"] == ["pistol", "A区"] and body["folder"] == "训练"
    listed = c.get("/documents", headers=ho).json()["documents"]
    assert listed[0]["filename"] == "renamed.pdf" and listed[0]["folder"] == "训练"

    c.post("/auth/register", json={"username": "bob", "password": "password123"})
    bob_token = _token(c, "bob")
    hb = {"Authorization": f"Bearer {bob_token}"}
    shared = c.post(f"/documents/{doc_id}/share", json={"username": "bob"}, headers=ho)
    assert shared.status_code == 201
    assert [s["username"] for s in shared.json()["shares"]] == ["bob"]
    bob_docs = c.get("/documents", headers=hb).json()["documents"]
    assert len(bob_docs) == 1 and bob_docs[0]["shared"] is True and bob_docs[0]["filename"] == "renamed.pdf"
    assert c.get(f"/documents/{doc_id}/pages/1", headers=hb).status_code == 200
    ask = c.post("/ask", json={"question": "CT-001 是什么？", "doc_id": doc_id}, headers=hb)
    assert ask.status_code == 200
    assert c.patch(f"/documents/{doc_id}", json={"filename": "hack.pdf"}, headers=hb).status_code == 404
    assert c.delete(f"/documents/{doc_id}", headers=hb).status_code == 404

    replaced = c.post(
        f"/documents/{doc_id}/replace",
        files={"file": ("v2.pdf", make_pdf("T-002 NEW VERSION"), "application/pdf")},
        headers=ho,
    )
    assert replaced.status_code == 200, replaced.text
    rb = replaced.json()
    assert rb["filename"] == "v2.pdf" and rb["folder"] == "训练" and rb["tags"] == ["pistol", "A区"]
    assert c.get(f"/documents/{doc_id}/pages/1", headers=ho).json()["text"].startswith("T-002")

    assert c.delete(f"/documents/{doc_id}/share/bob", headers=ho).status_code == 204
    assert c.get(f"/documents/{doc_id}/pages/1", headers=hb).status_code == 404
    assert c.get("/documents", headers=hb).json()["documents"] == []


def test_feedback_and_audit_export(doc_client):
    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}
    fb = c.post("/feedback", json={"rating": 1, "question": "q1", "answer": "a1", "comment": "good"}, headers=h)
    assert fb.status_code == 201 and fb.json()["id"] > 0
    assert c.post("/feedback", json={"rating": 0, "question": "q", "answer": "a"}, headers=h).status_code == 400
    assert c.post("/feedback", json={"rating": -1, "question": "q", "answer": "a"}, headers=h).status_code == 201
    items = c.get("/admin/feedback", headers=h).json()["items"]
    assert len(items) == 2 and {i["rating"] for i in items} == {1, -1}
    csv_resp = c.get("/admin/feedback/export", headers=h)
    assert csv_resp.status_code == 200 and "q1" in csv_resp.text and "rating" in csv_resp.text
    audit_csv = c.get("/admin/audit/export", headers=h)
    assert audit_csv.status_code == 200 and "event" in audit_csv.text and "register" in audit_csv.text
    audit = c.get("/admin/audit?limit=50", headers=h).json()["items"]
    assert any(it["event"] == "feedback" for it in audit)


def test_session_share_and_printable_export(doc_client):
    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}
    sid = c.post("/sessions", headers=h).json()["id"]
    assert c.post("/ask", json={"question": "CT-001 <script>", "session_id": sid}, headers=h).status_code == 200
    share = c.post(f"/sessions/{sid}/share", headers=h)
    assert share.status_code == 201
    shared_url = share.json()["url"]
    public = c.get(shared_url)
    assert public.status_code == 200
    assert "CT-001 &lt;script&gt;" in public.text and "回答" in public.text
    assert "event: warning" not in public.text
    printable = c.get(f"/sessions/{sid}/export/html?print=1", headers=h)
    assert printable.status_code == 200 and "window.print()" in printable.text
    assert c.get(f"/sessions/{sid}/export/html", headers=h).status_code == 200
    revoke = c.delete(f"/sessions/{sid}/shares/{share.json()['token']}", headers=h)
    assert revoke.status_code == 204
    assert c.get(shared_url).status_code == 404


def test_totp_reset_password_profile_and_api_tokens(doc_client, monkeypatch):
    import app as app_mod

    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}

    profile = c.patch("/auth/profile", json={"email": "tester@example.com"}, headers=h)
    assert profile.status_code == 200 and profile.json()["email"] == "tester@example.com"

    setup = c.post("/auth/totp/setup", headers=h)
    assert setup.status_code == 200
    secret = setup.json()["secret"]
    assert setup.json()["uri"].startswith("otpauth://totp/")
    assert c.post("/auth/totp/enable", json={"code": "000000"}, headers=h).status_code == 400
    assert c.post("/auth/totp/enable", json={"code": totp_mod.totp_now(secret)}, headers=h).status_code == 200
    assert c.get("/auth/me", headers=h).json()["totp_enabled"] is True
    c.post("/auth/logout", headers=h)
    assert c.post("/auth/login", json={"username": "tester", "password": "password123"}).status_code == 401
    login = c.post(
        "/auth/login",
        json={"username": "tester", "password": "password123", "totp_code": totp_mod.totp_now(secret)},
    )
    assert login.status_code == 200
    h = {"Authorization": f"Bearer {login.json()['token']}"}
    assert c.post("/auth/totp/disable", json={"password": "bad"}, headers=h).status_code == 400
    assert c.post("/auth/totp/disable", json={"password": "password123"}, headers=h).status_code == 200

    sent: list[dict] = []
    monkeypatch.setattr(app_mod, "send_email", lambda to, subject, body: sent.append({"to": to, "subject": subject, "body": body}) or True)
    forgot = c.post("/auth/forgot-password", json={"identifier": "tester"})
    assert forgot.status_code == 200 and "如果账号存在" in forgot.json()["message"]
    assert len(sent) == 1 and sent[0]["to"] == "tester@example.com"
    reset_token = sent[0]["body"].split("token=")[1].split()[0]
    reset = c.post("/auth/reset-password", json={"token": reset_token, "new_password": "newpass123"})
    assert reset.status_code == 200
    assert c.post("/auth/login", json={"username": "tester", "password": "password123"}).status_code == 401
    login2 = c.post("/auth/login", json={"username": "tester", "password": "newpass123"})
    assert login2.status_code == 200
    h2 = {"Authorization": f"Bearer {login2.json()['token']}"}
    # reset token 单次使用
    assert c.post("/auth/reset-password", json={"token": reset_token, "new_password": "otherpass123"}).status_code == 400

    read_tok = c.post("/auth/tokens", json={"name": "reader", "scopes": "read"}, headers=h2).json()
    hr = {"Authorization": f"Bearer {read_tok['token']}"}
    assert c.get("/documents", headers=hr).status_code == 200
    assert c.post("/sessions", headers=hr).status_code == 403
    write_tok = c.post("/auth/tokens", json={"name": "writer", "scopes": "write"}, headers=h2).json()
    hw = {"Authorization": f"Bearer {write_tok['token']}"}
    assert c.post("/sessions", headers=hw).status_code == 201
    assert c.delete(f"/auth/tokens/{read_tok['id']}", headers=h2).status_code == 204
    assert c.get("/documents", headers=hr).status_code == 401


def test_shared_rate_limit_across_store_instances(tmp_path):
    db = tmp_path / "shared.sqlite"
    a = UserStore(str(db))
    b = UserStore(str(db))
    try:
        assert a.rate_limit_allow("login:1.2.3.4", 1, 60, now=100.0) is True
        assert b.rate_limit_allow("login:1.2.3.4", 1, 60, now=101.0) is False
        assert b.rate_limit_allow("login:1.2.3.4", 1, 60, now=200.0) is True
    finally:
        a.close()
        b.close()


def test_api_rate_limit_returns_429_and_audits(doc_client):
    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}
    statuses: list[int] = []
    for _ in range(25):
        r = c.post("/auth/register", json={"username": "x", "password": "short"})
        statuses.append(r.status_code)
        if r.status_code == 429:
            break
    assert statuses[-1] == 429 and 400 in statuses
    items = c.get("/admin/audit?limit=50", headers=h).json()["items"]
    assert any(it["event"] == "rate_limited" for it in items)
    # 反馈限流也走共享存储（当前未耗尽 60 次/分钟上限）
    assert c.post("/feedback", json={"rating": 1, "question": "q", "answer": "a"}, headers=h).status_code == 201


def test_password_policy_and_store_error_branches(tmp_path):
    from auth import validate_password, verify_password

    with pytest.raises(ValueError, match="128"):
        validate_password("a1" * 65)
    with pytest.raises(ValueError, match="常见"):
        validate_password("password1")
    with pytest.raises(ValueError, match="字母和数字"):
        validate_password("abcdefgh")
    with pytest.raises(ValueError, match="用户名"):
        validate_password("alice12345", "alice")
    assert validate_password("goodpass123", "alice") == "goodpass123"
    assert verify_password("x", "md5$1$aa$bb") is False

    store = UserStore(str(tmp_path / "u.sqlite"))
    try:
        assert store.login_lock_remaining("nobody") == 0
        with pytest.raises(ValueError, match="角色"):
            store.register("bob", "password123", role="root")
        with pytest.raises(ValueError, match="用户不存在"):
            store.change_password("nope", "password123", "newpass123")
        with pytest.raises(ValueError, match="用户不存在"):
            store.reset_password("nope", "newpass123")
        with pytest.raises(ValueError, match="用户不存在"):
            store.set_role("nope", "admin")
        with pytest.raises(ValueError, match="用户不存在"):
            store.set_email("nope", "a@b.c")
        with pytest.raises(ValueError, match="用户不存在"):
            store.set_disabled("nope", True)
        user, _ = store.register("alice", "password123")
        with pytest.raises(ValueError, match="角色"):
            store.set_role(user["id"], "bad")
        with pytest.raises(ValueError, match="用户不存在"):
            store.delete_user("nope")
        assert store.verify_token("bad.token") is None
        assert store.verify_token("abc.def") is None
    finally:
        store.close()


def test_profile_feedback_document_and_session_error_branches(doc_client):
    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}
    assert c.patch("/auth/profile", json={"email": "bad"}, headers=h).status_code == 400
    assert c.post("/feedback", json={"rating": 1, "question": " ", "answer": " "}, headers=h).status_code == 400
    assert c.post("/auth/totp/disable", json={"password": "password123"}, headers=h).status_code == 400
    assert c.post("/auth/totp/enable", json={"code": "000000"}, headers=h).status_code == 400
    assert c.post("/sessions/nope/share", headers=h).status_code == 404
    assert c.delete("/sessions/nope/shares/x", headers=h).status_code == 404
    assert c.get("/sessions/nope/export/html", headers=h).status_code == 404
    sid = c.post("/sessions", headers=h).json()["id"]
    assert c.delete(f"/sessions/{sid}/shares/nope", headers=h).status_code == 404
    assert c.post("/documents", files={"file": ("a.txt", b"hi", "text/plain")}, headers=h).status_code == 400
    assert c.post("/documents", files={"file": ("a.pdf", b"", "application/pdf")}, headers=h).status_code == 400
    assert c.post("/documents", files={"file": ("a.pdf", b"notpdf", "application/pdf")}, headers=h).status_code == 400
    pdf = make_pdf("CT-001 errors")
    up = c.post("/documents", files={"file": ("dup.pdf", pdf, "application/pdf")}, headers=h)
    assert up.status_code == 201
    doc_id = up.json()["id"]
    assert c.post("/documents", files={"file": ("dup.pdf", pdf, "application/pdf")}, headers=h).status_code == 409
    assert c.get(f"/documents/{doc_id}/pages/99", headers=h).status_code == 404
    assert c.get(f"/documents/{doc_id}/pages/1/images/0?variant=bad", headers=h).status_code == 400
    assert c.get("/documents/nope/pages/1", headers=h).status_code == 404
    assert c.get("/documents/nope/pages/1/images", headers=h).status_code == 404


def test_llm_daily_budget_blocks_ask_and_stream(doc_client, monkeypatch):
    import app as app_mod

    c = doc_client
    token = _token(c, "tester")
    h = {"Authorization": f"Bearer {token}"}
    monkeypatch.setattr(app_mod.settings, "llm_price_input_per_1m", 1.0)
    monkeypatch.setattr(app_mod.settings, "llm_price_output_per_1m", 1.0)
    monkeypatch.setattr(app_mod.settings, "llm_daily_budget_usd", 0.00001)
    app_mod.metrics.record_llm(100, 0, ok=True)  # 0.0001 USD >= budget
    usage = app_mod.metrics.daily_llm_usage()
    assert usage["calls"] >= 1 and usage["prompt_tokens"] >= 100
    r = c.post("/ask", json={"question": "CT-001 是什么？"}, headers=h)
    assert r.status_code == 429 and "额度" in r.json()["detail"]
    r2 = c.post("/ask/stream", json={"question": "CT-001 是什么？"}, headers=h)
    assert r2.status_code == 429
    # 提高预算后恢复
    monkeypatch.setattr(app_mod.settings, "llm_daily_budget_usd", 100.0)
    ok = c.post("/ask", json={"question": "CT-001 是什么？"}, headers=h)
    assert ok.status_code == 200
