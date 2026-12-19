import time

import pytest

import images
import ingest
from auth import UserStore
from rag import Retriever
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf
from watcher import UploadWatcher


@pytest.fixture()
def watch_env(monkeypatch, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingest, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    store = DocumentStore(url=":memory:", collection="watch_chunks", registry_path=":memory:")
    retriever = Retriever.__new__(Retriever)
    retriever.store = store
    retriever.model = FakeEmbedModel()
    retriever.top_k = 4
    retriever.dense_top_n = 20
    retriever.rerank_top_n = 15
    retriever.reranker = None
    retriever._epoch = None
    retriever.refresh()
    users = UserStore(":memory:")
    watcher = UploadWatcher(retriever, users, upload_dir=uploads, interval=10.0)
    return retriever, users, watcher, uploads


def test_watcher_imports_dropped_pdf_and_is_idempotent(watch_env):
    retriever, users, watcher, uploads = watch_env
    pdf_path = uploads / "ancient-new.pdf"
    pdf_path.write_bytes(make_pdf("CT-001 G2 hold both"))

    ingested = watcher.scan_once()
    assert len(ingested) == 1
    doc = ingested[0]
    assert doc["filename"] == "ancient-new.pdf"
    assert doc["owner_id"] == "legacy"
    assert retriever.store.get_document(doc["id"]) is not None
    assert len([c for c in retriever.chunks if c.get("kind") == "detail"]) == 1
    canonical = uploads / f"{doc['id']}.pdf"
    assert canonical.is_file()

    # 原文件 + 生成的规范副本在后续扫描都不应重复入库
    assert watcher.scan_once() == []
    assert len(retriever.store.list_documents()) == 1

    # 同内容另放一个文件名 → 标记 duplicate 跳过
    dup_path = uploads / "copy-same.pdf"
    dup_path.write_bytes(pdf_path.read_bytes())
    assert watcher.scan_once() == []
    state = retriever.store.watcher_get(str(dup_path))
    assert state is not None and state["status"] == "duplicate" and state["doc_id"] == doc["id"]

    # 非 PDF 内容 / 损坏文件跳过且不会阻断其他文件
    bad = uploads / "broken.pdf"
    bad.write_text("not a pdf", encoding="utf-8")
    good2 = uploads / "second.pdf"
    good2.write_bytes(make_pdf("T-081 second map"))
    ingested2 = watcher.scan_once()
    assert [d["filename"] for d in ingested2] == ["second.pdf"]
    assert retriever.store.watcher_get(str(bad))["status"] == "invalid"

    # 删除文档后，原投放文件仍在目录中也不会被再次自动入库
    doc_id = doc["id"]
    assert retriever.store.delete_document(doc_id) is True
    retriever.refresh()
    assert watcher.scan_once() == []
    assert retriever.store.get_document(doc_id) is None

    # 删除后重新触碰（mtime 变化）原文件视为重新投放，可再次入库
    st = pdf_path.stat()
    import os

    os.utime(pdf_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    reingested = watcher.scan_once()
    assert [d["filename"] for d in reingested] == ["ancient-new.pdf"]


def test_watcher_owner_defaults_to_first_admin(watch_env):
    retriever, users, watcher, uploads = watch_env
    admin, _ = users.register("admin", "password123")
    users.register("bob", "password456")
    (uploads / "admin-drop.pdf").write_bytes(make_pdf("CT-001 admin owned"))
    ingested = watcher.scan_once()
    assert len(ingested) == 1
    doc = retriever.store.get_document(ingested[0]["id"])
    assert doc is not None and doc["owner_id"] == admin["id"]
    assert [d["id"] for d in retriever.store.list_documents(admin["id"])] == [ingested[0]["id"]]


def test_watcher_respects_cross_worker_lease_and_stops_cleanly(watch_env):
    retriever, users, watcher, uploads = watch_env
    (uploads / "leased.pdf").write_bytes(make_pdf("CT-001 leased"))
    store = retriever.store
    assert store.acquire_lease("upload_watcher", "other-worker", ttl_seconds=30) is True
    assert watcher.scan_once() == []
    assert store.list_documents() == []
    store.release_lease("upload_watcher", "other-worker")
    assert len(watcher.scan_once()) == 1

    # 释放后其他 worker 可以再次拿租约
    assert store.acquire_lease("upload_watcher", "other-worker", ttl_seconds=30) is True
    assert store.acquire_lease("upload_watcher", "another-worker", ttl_seconds=30) is False
    store.release_lease("upload_watcher", "other-worker")

    # start/stop 线程：间隔很短时也能干净退出
    fast = UploadWatcher(retriever, users, upload_dir=uploads, interval=0.05)
    fast.start()
    time.sleep(0.2)
    fast.stop()
    assert fast._thread is not None and not fast._thread.is_alive()


def test_watcher_scan_no_upload_dir_returns_empty(tmp_path, watch_env):
    retriever, users, _, _ = watch_env
    watcher = UploadWatcher(retriever, users, upload_dir=tmp_path / "missing", interval=1.0)
    assert watcher.scan_once() == []


def test_watcher_configured_owner_and_error_accounting(watch_env, monkeypatch):
    import app as app_mod

    retriever, users, watcher, uploads = watch_env
    bob, _ = users.register("bob", "password123")
    monkeypatch.setattr(app_mod.settings, "auto_ingest_owner", "bob")
    (uploads / "bob-drop.pdf").write_bytes(make_pdf("CT-001 bob owned"))
    ingested = watcher.scan_once()
    assert len(ingested) == 1 and ingested[0]["owner_id"] == bob["id"]

    # 配置为不存在的归属人时回退首个管理员
    users.register("carol", "password456")
    admin = users.first_admin()
    assert admin is not None
    monkeypatch.setattr(app_mod.settings, "auto_ingest_owner", "no-such-user")
    (uploads / "fallback.pdf").write_bytes(make_pdf("T-081 fallback owner"))
    ingested2 = watcher.scan_once()
    assert len(ingested2) == 1 and ingested2[0]["owner_id"] == admin["id"]

    # 单个文件入库异常时记录错误状态，不阻断同批其他文件
    import watcher as watcher_mod

    real_ingest = watcher_mod.ingest_pdf

    def flaky_ingest(data, filename, doc_id, store, model, **kwargs):
        if filename == "broken-parse.pdf":
            raise RuntimeError("parse boom")
        return real_ingest(data, filename, doc_id, store, model, **kwargs)

    monkeypatch.setattr(watcher_mod, "ingest_pdf", flaky_ingest)
    bad_pdf = uploads / "broken-parse.pdf"
    bad_pdf.write_bytes(make_pdf("CT-002 will fail"))
    good_pdf = uploads / "ok-after-bad.pdf"
    good_pdf.write_bytes(make_pdf("CT-003 ok"))
    ingested3 = watcher.scan_once()
    assert [d["filename"] for d in ingested3] == ["ok-after-bad.pdf"]
    assert retriever.store.watcher_get(str(bad_pdf))["status"] == "error"
    assert retriever.store.watcher_get(str(good_pdf))["status"] == "imported"
