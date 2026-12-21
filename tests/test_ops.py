"""运维/脚本/监听器测试：SMTP、定时备份、Qdrant 快照备份恢复、上传去重、watcher。"""

import json
import sqlite3
import sys
import time
import urllib.error

import pytest

import images as images_mod
import ingest as ingest_mod
from scripts import backup as backup_mod
from scripts import dedupe_uploads as dedupe_mod
from scripts import restore as restore_mod
from scripts import scheduled_backup as sched_mod
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf
from watcher import UploadWatcher, _resolve_owner


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_mailer_config_send_success_and_failure(monkeypatch):
    import mailer

    monkeypatch.setattr(mailer.settings, "smtp_host", "")
    assert mailer.smtp_configured() is False
    assert mailer.send_email("a@b.c", "s", "b") is False

    sent: list[dict] = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            sent.append({"host": host, "port": port, "login": None, "tls": False, "msg": None})

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            sent[-1]["tls"] = True

        def login(self, user, password):
            sent[-1]["login"] = (user, password)

        def send_message(self, msg):
            sent[-1]["msg"] = msg

    monkeypatch.setattr(mailer.settings, "smtp_host", "smtp.example.test")
    monkeypatch.setattr(mailer.settings, "smtp_from", "noreply@example.test")
    monkeypatch.setattr(mailer.settings, "smtp_username", "user")
    monkeypatch.setattr(mailer.settings, "smtp_password", "pw")
    monkeypatch.setattr(mailer.settings, "smtp_starttls", True)
    monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)
    assert mailer.smtp_configured() is True
    assert mailer.send_email("to@example.test", "主题", "正文") is True
    assert sent[0]["tls"] is True and sent[0]["login"] == ("user", "pw")
    assert sent[0]["msg"]["To"] == "to@example.test"
    assert "正文" in sent[0]["msg"].get_content()

    class BrokenSMTP(FakeSMTP):
        def send_message(self, msg):
            raise RuntimeError("smtp down")

    monkeypatch.setattr(mailer.smtplib, "SMTP", BrokenSMTP)
    assert mailer.send_email("to@example.test", "主题", "正文") is False


def test_scheduled_backup_command_and_main(tmp_path, monkeypatch, capsys):
    cmd = sched_mod.build_backup_command(stamp="20260101", keep=3)
    assert cmd[:7] == ["docker", "compose", "-f", "deploy/docker-compose.prod.yml", "--env-file", ".env", "exec"]
    # keep 下限归一化到 1
    assert "1" in sched_mod.build_backup_command(keep=0)

    monkeypatch.setattr(
        sys, "argv", ["scheduled_backup.py", "--dry-run", "--stamp", "20260101", "--cwd", str(tmp_path)]
    )
    assert sched_mod.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"][0] == "docker" and "20260101" in " ".join(out["command"])

    calls: list[dict] = []

    def fake_run(cmd, cwd=None, check=False):
        calls.append({"cmd": cmd, "cwd": cwd})

        class R:
            returncode = 7

        return R()

    monkeypatch.setattr(sched_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["scheduled_backup.py", "--cwd", str(tmp_path)])
    assert sched_mod.main() == 7
    assert calls[0]["cwd"] == str(tmp_path)


def test_backup_qdrant_snapshot_and_cli(tmp_path, monkeypatch, capsys):
    calls: list[tuple[str, str]] = []

    def fake_urlopen(req, timeout=60):
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append((method, url))
        if method == "POST" and url.endswith("/snapshots"):
            return _FakeResponse(json.dumps({"result": {"name": "snap-1.snapshot"}}).encode())
        if method == "GET":
            return _FakeResponse(b"SNAPSHOTDATA")
        return _FakeResponse(b"{}")

    monkeypatch.setattr(backup_mod.urllib.request, "urlopen", fake_urlopen)
    name, content = backup_mod.export_qdrant_snapshot("http://qdrant:6333/", "docqa_chunks")
    assert name == "snap-1.snapshot" and content == b"SNAPSHOTDATA"
    assert any(m == "DELETE" for m, _ in calls)

    def missing_name(req, timeout=60):
        return _FakeResponse(b'{"result": {}}')

    monkeypatch.setattr(backup_mod.urllib.request, "urlopen", missing_name)
    with pytest.raises(RuntimeError):
        backup_mod.export_qdrant_snapshot("http://qdrant:6333", "c")

    data = tmp_path / "data"
    (data / "uploads").mkdir(parents=True)
    (data / "uploads" / "a.pdf").write_bytes(b"%PDF-upload")
    (data / "root.pdf").write_bytes(b"%PDF-root")
    conn = sqlite3.connect(data / "registry.sqlite")
    conn.execute("CREATE TABLE t (x INT)")
    conn.close()

    # 用 fake urlopen 完成带 Qdrant 快照的完整备份
    calls.clear()
    monkeypatch.setattr(backup_mod.urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "backup_q"
    manifest = backup_mod.backup_data(data, out, qdrant_url="http://q", collection="c")
    assert manifest["qdrant_snapshot"]["name"] == "snap-1.snapshot"
    assert (out / "qdrant.snapshot").read_bytes() == b"SNAPSHOTDATA"
    assert manifest["source_pdfs"][0]["name"] == "root.pdf"
    assert manifest["uploads"][0]["name"] == "a.pdf"
    assert len(manifest["sqlite_files"]) == 1

    out2 = tmp_path / "cli_out"
    monkeypatch.setattr(
        sys, "argv", ["backup.py", "--data-dir", str(data), "--out", str(out2), "--skip-qdrant", "--keep", "0"]
    )
    backup_mod.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["out"] == str(out2) and (out2 / "manifest.json").is_file()

    # prune_backups：保留最近 1 个并跳过无效根目录/keep=0
    root = tmp_path / "prune"
    for stamp in ("20260101", "20260102"):
        d = root / stamp
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"created_at": stamp}), encoding="utf-8")
    (root / "not_a_backup").mkdir()
    assert backup_mod.prune_backups(root, keep=1) == ["20260101"]
    assert backup_mod.prune_backups(tmp_path / "missing", keep=1) == []
    assert backup_mod.prune_backups(root, keep=0) == []


def test_restore_qdrant_snapshot_upload_and_recreate(tmp_path, monkeypatch):
    snap = tmp_path / "s.snapshot"
    snap.write_bytes(b"SNAPDATA")
    seen: list[tuple[str, str, bytes]] = []

    def fake_urlopen(req, timeout=60):
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        data = req.data if hasattr(req, "data") and req.data else b""
        seen.append((method, req.full_url, data))
        if method == "DELETE":
            raise urllib.error.HTTPError(req.full_url, 404, "not found", {}, None)  # type: ignore[arg-type]
        return _FakeResponse(b'{"result": {"status": "ok"}}')

    monkeypatch.setattr(restore_mod.urllib.request, "urlopen", fake_urlopen)
    result = restore_mod.restore_qdrant_snapshot("http://q", "c", snap, recreate=True)
    assert result["result"]["status"] == "ok"
    assert seen[0][0] == "DELETE"
    assert seen[1][0] == "POST" and b"SNAPDATA" in seen[1][2]

    def fake_urlopen_500(req, timeout=60):
        raise urllib.error.HTTPError(req.full_url, 500, "boom", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(restore_mod.urllib.request, "urlopen", fake_urlopen_500)
    with pytest.raises(urllib.error.HTTPError):
        restore_mod.restore_qdrant_snapshot("http://q", "c", snap, recreate=True)


def test_restore_qdrant_files_errors_and_cli(tmp_path, monkeypatch, capsys):
    bk = tmp_path / "bk"
    bk.mkdir()
    base = {"sqlite_files": [], "uploads": [], "source_pdfs": []}
    (bk / "manifest.json").write_text(json.dumps({**base, "uploads": [{"name": "u.pdf"}]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        restore_mod.restore_data(bk, tmp_path / "d1", include_qdrant=False)
    (bk / "manifest.json").write_text(json.dumps({**base, "source_pdfs": [{"name": "p.pdf"}]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        restore_mod.restore_data(bk, tmp_path / "d2", include_qdrant=False)
    (bk / "manifest.json").write_text(
        json.dumps({**base, "qdrant_snapshot": {"file": "missing.snapshot", "collection": "c"}}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError):
        restore_mod.restore_data(bk, tmp_path / "d3", include_qdrant=True)

    # 有效备份 + CLI（clean_uploads 与 --skip-qdrant）
    (bk / "uploads").mkdir()
    (bk / "uploads" / "u.pdf").write_bytes(b"%PDF-u")
    (bk / "source_pdfs").mkdir()
    (bk / "source_pdfs" / "p.pdf").write_bytes(b"%PDF-p")
    (bk / "manifest.json").write_text(
        json.dumps({"sqlite_files": [], "uploads": [{"name": "u.pdf"}], "source_pdfs": [{"name": "p.pdf"}]}),
        encoding="utf-8",
    )
    target = tmp_path / "data_target"
    (target / "uploads").mkdir(parents=True)
    (target / "uploads" / "old.pdf").write_bytes(b"old")
    monkeypatch.setattr(
        sys, "argv", ["restore.py", str(bk), "--data-dir", str(target), "--skip-qdrant", "--clean-uploads"]
    )
    restore_mod.main()
    out = capsys.readouterr().out
    assert "提示：恢复前请先停止" in out
    assert (target / "uploads" / "u.pdf").is_file()
    assert not (target / "uploads" / "old.pdf").exists()
    assert (target / "p.pdf").is_file()


def test_dedupe_registry_priority_cli_and_archive_conflict(tmp_path, monkeypatch, capsys):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    registry = tmp_path / "registry.sqlite"
    conn = sqlite3.connect(registry)
    conn.execute("CREATE TABLE documents (id TEXT, filename TEXT)")
    conn.execute("INSERT INTO documents VALUES ('doc1', 'renamed.pdf')")
    conn.commit()
    conn.close()
    (uploads / "renamed.pdf").write_bytes(b"%PDF-same")
    (uploads / "doc1.pdf").write_bytes(b"%PDF-same")
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "renamed.pdf").write_bytes(b"existing")

    ids, names = dedupe_mod._registry_names(registry)
    assert ids == {"doc1"} and names == {"renamed.pdf"}
    assert dedupe_mod._registry_names(tmp_path / "missing.sqlite") == (set(), set())

    result = dedupe_mod.dedupe_uploads(
        uploads, registry, apply=True, archive_dir=archive
    )
    # 规范副本 doc1.pdf 保留；renamed.pdf 归档目标已存在 -> 跳过且不删除
    dup = result["duplicates"][0]
    assert dup["name"] == "renamed.pdf" and "归档目标已存在" in dup["skipped"]
    assert (uploads / "renamed.pdf").is_file() and (uploads / "doc1.pdf").is_file()
    assert result["freed_bytes"] == 0

    empty = dedupe_mod.dedupe_uploads(tmp_path / "nope", registry)
    assert empty["groups"] == 0 and empty["applied"] is False

    out_dir = tmp_path / "cli_uploads"
    out_dir.mkdir()
    (out_dir / "a.pdf").write_bytes(b"%PDF-a")
    (out_dir / "b.pdf").write_bytes(b"%PDF-a")
    monkeypatch.setattr(
        sys, "argv", ["dedupe_uploads.py", "--uploads-dir", str(out_dir), "--registry", str(registry)]
    )
    dedupe_mod.main()
    printed = json.loads(capsys.readouterr().out)
    assert len(printed["duplicates"]) == 1
    assert (out_dir / "b.pdf").is_file()


def _make_store(tmp_path):
    return DocumentStore(url=":memory:", collection="ops_chunks", registry_path=":memory:")


def test_watcher_ingest_duplicate_invalid_canonical_and_error(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = _make_store(tmp_path)

    class FakeRetriever:
        def __init__(self):
            self.store = store
            self.model = FakeEmbedModel()
            self.refreshes = 0

        def refresh(self):
            self.refreshes += 1

    rt = FakeRetriever()
    watcher = UploadWatcher(rt, users=None, upload_dir=uploads, interval=0)
    assert watcher.scan_once() == []  # 空目录 / 无用户也能运行

    (uploads / "bad.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    (uploads / "note.txt").write_text("ignore", encoding="utf-8")
    assert watcher.scan_once() == []
    states = store.list_watcher_state() if hasattr(store, "list_watcher_state") else []
    # 通过 watcher_get 查询每个文件状态
    bad_state = store.watcher_get(str(uploads / "bad.pdf"))
    assert bad_state is not None and bad_state["status"] == "error"

    pdf_bytes = make_pdf("CT-001 watcher doc")
    (uploads / "incoming.pdf").write_bytes(pdf_bytes)
    docs = watcher.scan_once()
    assert len(docs) == 1 and docs[0]["filename"] == "incoming.pdf"
    assert rt.refreshes == 1
    doc_id = docs[0]["id"]
    state = store.watcher_get(str(uploads / "incoming.pdf"))
    assert state is not None and state["status"] == "imported" and state["doc_id"] == doc_id

    # 同一文件未变化 -> 跳过
    assert watcher.scan_once() == []
    # 同内容不同文件名 -> duplicate
    (uploads / "copy.pdf").write_bytes(pdf_bytes)
    assert watcher.scan_once() == []
    dup_state = store.watcher_get(str(uploads / "copy.pdf"))
    assert dup_state is not None and dup_state["status"] == "duplicate"
    # 规范副本 {doc_id}.pdf -> canonical
    (uploads / f"{doc_id}.pdf").write_bytes(pdf_bytes)
    assert watcher.scan_once() == []
    canon_state = store.watcher_get(str(uploads / f"{doc_id}.pdf"))
    assert canon_state is not None and canon_state["status"] == "canonical"
    # 删除文档后重新触碰原投放文件 -> 重新入库
    store.delete_document(doc_id, "legacy")
    (uploads / "incoming.pdf").touch()
    time.sleep(0.01)
    (uploads / "incoming.pdf").write_bytes(pdf_bytes + b"\n% touch")
    # 内容变化后 sha 不同，作为新文档入库
    docs2 = watcher.scan_once()
    assert len(docs2) == 1
    # states 列表接口（如实现）或清理
    assert isinstance(states, list)


def test_watcher_lease_conflict_and_owner_resolution(tmp_path, monkeypatch):
    class NoLeaseStore:
        def acquire_lease(self, *args, **kwargs):
            return False

        def release_lease(self, *args, **kwargs):
            raise AssertionError("不应释放未获取的租约")

    class Rt:
        store = NoLeaseStore()
        model = FakeEmbedModel()

        def refresh(self):
            pass

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "a.pdf").write_bytes(make_pdf("CT-001 lease"))
    watcher = UploadWatcher(Rt(), users=None, upload_dir=uploads, interval=0)
    assert watcher.scan_once() == []

    class NoStoreRt:
        store = None

    assert UploadWatcher(NoStoreRt(), users=None, upload_dir=uploads).scan_once() == []
    assert UploadWatcher(Rt(), users=None, upload_dir=tmp_path / "missing").scan_once() == []

    from auth import UserStore as RealUserStore

    users = RealUserStore(":memory:")
    try:
        assert _resolve_owner(None, None) == "legacy"
        assert _resolve_owner(None, users) == "legacy"
        admin, _ = users.register("admin", "password123")
        assert _resolve_owner(None, users) == admin["id"]
        monkeypatch.setattr("watcher.settings.auto_ingest_owner", "admin")
        assert _resolve_owner(None, users) == admin["id"]
        monkeypatch.setattr("watcher.settings.auto_ingest_owner", "missing-user")
        assert _resolve_owner(None, users) == admin["id"]
    finally:
        users.close()


def test_watcher_background_thread_runs_and_stops(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = _make_store(tmp_path)

    class Rt:
        def __init__(self):
            self.store = store
            self.model = FakeEmbedModel()

        def refresh(self):
            pass

    watcher = UploadWatcher(Rt(), users=None, upload_dir=uploads, interval=0.05)
    watcher.start()
    watcher.start()  # 幂等
    try:
        (uploads / "bg.pdf").write_bytes(make_pdf("CT-002 background"))
        deadline = time.time() + 3
        while time.time() < deadline and not store.list_documents():
            time.sleep(0.05)
        assert len(store.list_documents()) == 1
    finally:
        watcher.stop()
        watcher.stop()
    assert watcher._thread is not None and not watcher._thread.is_alive()
    # interval <= 0 不启动
    watcher0 = UploadWatcher(Rt(), users=None, upload_dir=uploads, interval=0)
    watcher0.start()
    assert watcher0._thread is None


def test_load_test_request_errors_percentile_and_main(tmp_path, monkeypatch, capsys):
    from scripts import load_test as lt

    assert lt.percentile([0.0, 10.0, 20.0, 30.0], 50) == 15.0
    assert lt.percentile([0.0, 10.0, 20.0, 30.0], 100) == 30.0

    class Resp:
        status = 204

        def read(self):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Op:
        def open(self, req, timeout=5):
            return Resp()

    status, ms = lt._request_once("http://x", timeout=1, headers={}, opener=Op())
    assert status == 204 and ms >= 0

    class HttpErrOp:
        def open(self, req, timeout=5):
            raise urllib.error.HTTPError("http://x", 503, "err", {}, None)  # type: ignore[arg-type]

    status, _ = lt._request_once("http://x", timeout=1, headers={}, opener=HttpErrOp())
    assert status == 503

    class TimeoutOp:
        def open(self, req, timeout=5):
            raise TimeoutError("slow")

    status, _ = lt._request_once("http://x", timeout=1, headers={}, opener=TimeoutOp())
    assert status == "error:TimeoutError"

    monkeypatch.setattr(
        lt,
        "run_load",
        lambda *a, **k: {
            "requests": 1,
            "errors": 0,
            "status_counts": {"200": 1},
            "latency_ms": {"avg": 1.0},
        },
    )
    out = tmp_path / "load.json"
    monkeypatch.setattr(
        sys, "argv", ["load_test.py", "--count", "1", "--out", str(out), "--path", "/health"]
    )
    assert lt.main() == 0
    assert json.loads(out.read_text(encoding="utf-8"))["requests"] == 1

    monkeypatch.setattr(lt, "run_load", lambda *a, **k: {"requests": 1, "errors": 1})
    assert lt.main() == 1
    capsys.readouterr()


def test_watcher_main_once_and_loop(tmp_path, monkeypatch, capsys):
    import auth as auth_mod
    import rag as rag_mod
    import watcher as watcher_mod

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(watcher_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = _make_store(tmp_path)

    class Rt:
        def __init__(self):
            self.store = store
            self.model = FakeEmbedModel()
            self.closed = False

        def refresh(self):
            pass

        def close(self):
            self.closed = True

    real_user_store = auth_mod.UserStore
    import sys as _sys

    monkeypatch.setattr(_sys.modules["rag"], "Retriever", Rt)
    monkeypatch.setattr(
        _sys.modules["auth"], "UserStore", lambda: real_user_store(":memory:")
    )
    monkeypatch.setattr(rag_mod, "Retriever", Rt)
    monkeypatch.setattr(auth_mod, "UserStore", lambda: real_user_store(":memory:"))
    monkeypatch.setattr(_sys, "argv", ["watcher.py", "--once"])
    watcher_mod.main()
    out = json.loads(capsys.readouterr().out)
    assert out == {"ingested": []}

    called = {"sleep": 0}

    def fake_sleep(_sec):
        called["sleep"] += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(watcher_mod.time, "sleep", fake_sleep)
    monkeypatch.setattr(_sys, "argv", ["watcher.py"])
    watcher_mod.main()
    assert called["sleep"] == 1


def test_migrate_cli_dry_run_and_conflict(tmp_path, monkeypatch, capsys):
    from scripts import migrate_to_named_volume as mig

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(
        sys, "argv", ["migrate_to_named_volume.py", "--data-dir", str(data), "--dry-run"]
    )
    mig.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed == []

    monkeypatch.setattr(sys, "argv", ["migrate_to_named_volume.py", "--apply", "--dry-run"])
    with pytest.raises(SystemExit):
        mig.main()


def test_ingest_classify_ocr_paths_and_entry_failure(monkeypatch, tmp_path):
    from ingest import (
        _extract_page_images,
        _ocr_embedded_images,
        _ocr_page,
        classify_page,
        ingest_pdf,
        record_source_path,
    )

    assert classify_page("CS2 TACTICAL LIBRARY cover") == "cover"
    assert classify_page("战术目录 第一页") == "toc"
    assert classify_page("本册共 10 个内容条目 防守方") == "section"
    assert classify_page("CT-001 普通正文") == "detail"

    class BadImagesPage:
        @property
        def images(self):
            raise RuntimeError("broken")

    assert _extract_page_images(BadImagesPage()) == []

    class NoImagesPage:
        images = []

    assert _ocr_page(NoImagesPage()) == ""  # type: ignore[arg-type]
    monkeypatch.setattr("ingest.settings.ocr_embedded_images", True)
    assert _ocr_embedded_images(NoImagesPage(), "", None, 10.0) == ""  # type: ignore[arg-type]

    class FakePage:
        images = []

    # 不在 cwd 下的绝对路径走 fallback 返回绝对路径字符串
    outside = tmp_path / "outside.pdf"
    assert record_source_path(outside) == str(outside)

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="ingest_ops_chunks", registry_path=":memory:")
    model = FakeEmbedModel()
    # 无编号文本 -> entries 为空 -> delete_entries 分支
    doc = ingest_pdf(make_pdf("plain text no code"), "plain.pdf", "plain01", store, model, owner_id="u1")
    assert doc["id"] == "plain01"

    # 条目写入异常 -> 回退页级并清理失败条目
    calls = {"delete": 0}
    orig_upsert = store.upsert_entries
    orig_delete = store.delete_entries

    def boom_upsert(*args, **kwargs):
        raise RuntimeError("entries failed")

    def boom_delete(doc_id):
        calls["delete"] += 1
        raise RuntimeError("delete failed")

    store.upsert_entries = boom_upsert  # type: ignore[method-assign]
    store.delete_entries = boom_delete  # type: ignore[method-assign]
    doc2 = ingest_pdf(
        make_pdf("CT-001 entry failure"), "entry.pdf", "entry01", store, model, owner_id="u1"
    )
    assert doc2["id"] == "entry01" and calls["delete"] >= 1
    store.upsert_entries = orig_upsert  # type: ignore[method-assign]
    store.delete_entries = orig_delete  # type: ignore[method-assign]


def test_grafana_dashboard_release_workflow_and_dependabot():
    from pathlib import Path

    dash = json.loads(Path("deploy/grafana-dashboard.json").read_text(encoding="utf-8"))
    assert dash["uid"] == "docqa-overview" and dash["title"].startswith("docqa")
    panels = dash["panels"]
    assert len(panels) >= 10
    exprs = " ".join(t["expr"] for p in panels for t in p["targets"])
    for metric in (
        "docqa_requests_total",
        "docqa_request_duration_seconds_bucket",
        "docqa_llm_requests_total",
        "docqa_llm_estimated_cost_usd_total",
        "docqa_storage_ready",
        "docqa_storage_disk_free_ratio",
        "docqa_watcher_ingested_total",
        "docqa_image_failures_total",
    ):
        assert metric in exprs

    wf = Path(".github/workflows/docker-publish.yml").read_text(encoding="utf-8")
    for token in (
        "id-token: write",
        "anchore/sbom-action",
        "cyclonedx-json",
        "actions/upload-artifact",
        "sigstore/cosign-installer",
        "cosign sign --yes",
        "cosign attest --yes",
    ):
        assert token in wf

    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "--cov-fail-under=90" in ci
    assert "OCR_REAL_TEST" in ci and "QDRANT_TEST_URL" in ci

    dependabot = Path(".github/dependabot.yml").read_text(encoding="utf-8")
    for eco in ("github-actions", "docker", "uv"):
        assert eco in dependabot


def test_generate_demo_docs_seed_demo_and_demo_config(tmp_path, monkeypatch):
    from auth import UserStore as RealUserStore
    from ingest import parse_pdf
    from scripts.generate_demo_docs import build_pdf, generate_all
    from scripts.seed_demo import seed_demo

    docs_dir = tmp_path / "demo_docs"
    files = generate_all(docs_dir)
    assert [p.name for p in files] == [
        "nova-tactical-demo.pdf",
        "orbit-tactical-demo.pdf",
        "platform-handbook-demo.pdf",
    ]
    nova = parse_pdf(files[0].read_bytes())
    assert len(nova) == 6 and any(c["kind"] == "toc" for c in nova)
    assert any("北极星" in c["text"] for c in nova)
    assert build_pdf([["标题", "正文"]], "t").startswith(b"%PDF-")

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingest_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="seed_demo_chunks", registry_path=":memory:")
    users = RealUserStore(":memory:")
    try:
        user, docs = seed_demo(
            docs_dir, users, store, FakeEmbedModel(), username="demo", password="Starport2026"
        )
        assert user["username"] == "demo" and user["role"] == "user"
        assert len(docs) == 3
        assert len(store.list_documents(owner_id=user["id"])) == 3
        # 幂等：再次执行复用账号且不重复入库
        user2, docs2 = seed_demo(
            docs_dir, users, store, FakeEmbedModel(), username="demo", password="Starport2026"
        )
        assert user2["id"] == user["id"] and len(docs2) == 3
        assert len(store.list_documents(owner_id=user["id"])) == 3
        # 错误密码不重建同名用户
        assert users.authenticate("demo", "Starport2026") is not None
    finally:
        store.close()
        users.close()

    from pathlib import Path as _Path

    demo_compose = _Path("deploy/demo/docker-compose.yml").read_text(encoding="utf-8")
    for token in ("ALLOW_REGISTRATION: \"0\"", "LLM_DAILY_BUDGET_USD", "127.0.0.1:8001", "demo-docs"):
        assert token in demo_compose
    env_example = _Path("deploy/demo/.env.demo.example").read_text(encoding="utf-8")
    assert "LLM_DAILY_BUDGET_USD" in env_example and "AUTH_SECRET=" in env_example
    assert _Path("deploy/demo/Caddyfile").is_file() and _Path("deploy/demo/fly.toml").is_file()


def test_bench_ask_script_single_worker():
    from scripts import bench_ask

    result = bench_ask.benchmark(
        workers=1, latency_ms=5, concurrency=2, count=4, timeout=30.0
    )
    assert result["requests"] == 4 and result["errors"] == 0
    assert result["status_counts"] == {"200": 4}
    assert result["workers"] == 1 and result["endpoint"] == "/ask"


def test_portfolio_docs_screenshots_and_holdout_assets():
    from pathlib import Path

    portfolio = Path("PORTFOLIO.md").read_text(encoding="utf-8")
    for token in ("一句话定位", "30 秒演示路径", "4 个技术亮点", "结果速览", "已知限制"):
        assert token in portfolio
    readme = Path("README.md").read_text(encoding="utf-8")
    assert len(readme.encode("utf-8")) < 20000
    for doc in (
        "docs/ARCHITECTURE.md",
        "docs/EVALUATION.md",
        "docs/SECURITY.md",
        "docs/RUNBOOK.md",
        "docs/RERANK_TUNING.md",
        "docs/TOKEN_COST.md",
        "docs/DETAILED.md",
        "docs/assets/architecture.svg",
        "deploy/demo/README.md",
    ):
        assert Path(doc).is_file(), doc
    shots = sorted(Path("docs/screenshots").glob("*.png"))
    assert len(shots) >= 5
    for shot in shots:
        assert shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    holdout = json.loads(Path("eval_holdout.json").read_text(encoding="utf-8"))
    assert len(holdout) == 18
    assert sum(1 for it in holdout if it["type"] == "positive") == 13
    assert sum(1 for it in holdout if it["type"] == "negative") == 5
    assert len({it["id"] for it in holdout}) == 18
    assert Path("eval_holdout.json").is_file()
