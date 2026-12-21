import hashlib
import io
import logging
import sqlite3

import numpy as np
import pytest
from PIL import Image

from constants import EMBED_DIM, EMBED_MODEL, INDEX_SCHEMA_VERSION
from ingest import doc_id_from_bytes, extract_codes, ingest_pdf, parse_pdf
from store import DocumentStore, DuplicateDocumentError
from tests.helpers import FakeEmbedModel, make_pdf


def make_store() -> DocumentStore:
    return DocumentStore(url=":memory:", collection="test_chunks", registry_path=":memory:")


def test_store_upsert_scroll_search_delete():
    store = make_store()
    doc = {"id": "d1", "filename": "a.pdf", "sha256": "sha1", "pages": 2, "chunks": 2, "created_at": "2026-01-01T00:00:00+00:00"}
    chunks = [
        {"page": 1, "text": "CT-001 手枪局 Navi", "kind": "detail", "codes": ["CT-001"]},
        {"page": 2, "text": "战术目录 CT-001", "kind": "toc", "codes": ["CT-001"]},
    ]
    vecs = np.eye(512)[:2]
    store.upsert_document(doc, chunks, vecs)
    assert [d["id"] for d in store.list_documents()] == ["d1"]
    assert len(store.scroll_chunks()) == 2
    assert len(store.scroll_chunks(doc_id="d1")) == 2
    assert len(store.scroll_chunks(doc_id="other")) == 0

    hits = store.search_dense(vecs[0], limit=5, doc_id="d1", kinds=["detail"])
    assert len(hits) == 1
    assert hits[0]["payload"]["page"] == 1
    assert hits[0]["payload"]["codes"] == ["CT-001"]

    toc_hits = store.search_dense(vecs[0], limit=5, doc_id="d1", exclude_kinds=["toc"], codes=["CT-001"])
    assert [h["payload"]["page"] for h in toc_hits] == [1]
    assert store.search_dense(vecs[0], limit=5, doc_id="d1", kinds=["toc"])[0]["payload"]["page"] == 2

    page = store.get_page("d1", 1)
    assert page["text"] == "CT-001 手枪局 Navi" and page["filename"] == "a.pdf"
    assert store.get_page("d1", 99) is None
    assert store.get_page("other", 1) is None

    assert store.delete_document("d1") is True
    assert store.list_documents() == []
    assert store.scroll_chunks() == []
    assert store.delete_document("d1") is False


def test_store_duplicate_sha_and_upsert_replaces():
    store = make_store()
    chunks = [{"page": 1, "text": "hello", "kind": "detail", "codes": []}]
    vec = np.eye(512)[:1]
    doc1 = {"id": "d1", "filename": "a.pdf", "sha256": "same", "pages": 1, "chunks": 1, "created_at": "t1"}
    store.upsert_document(doc1, chunks, vec)
    doc2 = {**doc1, "id": "d2", "filename": "b.pdf"}
    with pytest.raises(DuplicateDocumentError):
        store.upsert_document(doc2, chunks, vec)
    # 同一 doc_id 重入库：先删旧点再写新点，数量不翻倍
    doc1_new = {**doc1, "sha256": "sha-new", "pages": 1, "chunks": 1, "created_at": "t2"}
    store.upsert_document(doc1_new, chunks, vec)
    assert len(store.scroll_chunks()) == 1
    assert store.list_documents()[0]["created_at"] == "t2"


def test_ingest_pdf_and_parse_pdf():
    data = make_pdf("CT-001 Pistol Navi clear A")
    chunks = parse_pdf(data)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 1
    assert chunks[0]["kind"] == "detail"
    assert chunks[0]["codes"] == ["CT-001"]
    assert extract_codes("ct-002 and T-081") == ["CT-002", "T-081"]

    store = make_store()
    doc = ingest_pdf(data, "mini.pdf", doc_id_from_bytes(data), store, FakeEmbedModel(), save_file=False)
    assert doc["chunks"] == 1 and doc["pages"] == 1
    assert store.find_by_sha(hashlib.sha256(data).hexdigest())["id"] == doc["id"]
    with pytest.raises(DuplicateDocumentError):
        ingest_pdf(data, "mini-copy.pdf", "other-doc", store, FakeEmbedModel(), save_file=False)


def test_index_meta_mismatch_and_recreate():
    store = make_store()
    doc = {"id": "d1", "filename": "a.pdf", "sha256": "s1", "pages": 1, "chunks": 1, "created_at": "t1"}
    store.upsert_document(doc, [{"page": 1, "text": "hello", "kind": "detail", "codes": []}], np.eye(512)[:1])

    rows = {
        r["key"]: r["value"]
        for r in store._db.execute(
            "SELECT key, value FROM index_meta WHERE collection = ?", ("test_chunks",)
        ).fetchall()
    }
    assert rows == {
        "embed_model": EMBED_MODEL,
        "embed_dim": str(EMBED_DIM),
        "schema_version": str(INDEX_SCHEMA_VERSION),
        "index_epoch": "1",
    }

    store._db.execute(
        "UPDATE index_meta SET value = 'other-model' WHERE collection = ? AND key = 'embed_model'",
        ("test_chunks",),
    )
    store._db.commit()
    with pytest.raises(RuntimeError, match="索引元数据与当前配置不一致"):
        store.ensure_collection()

    store.recreate_collection()
    assert store.list_documents() == []
    assert store.scroll_chunks() == []
    rows = {
        r["key"]: r["value"]
        for r in store._db.execute(
            "SELECT key, value FROM index_meta WHERE collection = ?", ("test_chunks",)
        ).fetchall()
    }
    assert rows["embed_model"] == EMBED_MODEL and rows["schema_version"] == str(INDEX_SCHEMA_VERSION)


def test_index_meta_backfilled_when_missing():
    store = make_store()
    store._db.execute("DELETE FROM index_meta")
    store._db.commit()
    store.ensure_collection()
    count = store._db.execute("SELECT COUNT(*) FROM index_meta WHERE collection = 'test_chunks'").fetchone()[0]
    assert count == 3


def test_upsert_rolls_back_old_points_on_qdrant_failure(monkeypatch):
    store = make_store()
    old_doc = {"id": "d1", "filename": "a.pdf", "sha256": "old-sha", "pages": 1, "chunks": 1, "created_at": "t1"}
    store.upsert_document(old_doc, [{"page": 1, "text": "旧内容", "kind": "detail", "codes": []}], np.eye(512)[:1])

    original_upsert = store.client.upsert
    calls = []
    failed = {"done": False}

    def flaky_upsert(*args, **kwargs):
        calls.append(1)
        if not failed["done"]:
            failed["done"] = True
            raise RuntimeError("qdrant write failed")
        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(store.client, "upsert", flaky_upsert)
    new_doc = {**old_doc, "filename": "new.pdf", "sha256": "new-sha", "created_at": "t2"}
    with pytest.raises(RuntimeError, match="qdrant write failed"):
        store.upsert_document(
            new_doc,
            [{"page": 1, "text": "新内容", "kind": "detail", "codes": []}],
            np.eye(512)[:1],
        )

    # 原始向量与注册表保持不变，且回滚确实重新 upsert 了旧点
    chunks = store.scroll_chunks("d1")
    assert len(chunks) == 1 and chunks[0]["text"] == "旧内容"
    assert store.get_document("d1")["filename"] == "a.pdf"
    assert store.find_by_sha("new-sha") is None
    assert len(calls) >= 2


def test_payload_index_failure_is_logged_not_swallowed(monkeypatch, caplog):
    store = make_store()
    store._is_remote = True

    def boom(*args, **kwargs):
        raise OSError("index unavailable")

    monkeypatch.setattr(store.client, "create_payload_index", boom)
    with caplog.at_level(logging.WARNING, logger="docqa.store"):
        store._ensure_payload_indexes()
    assert "创建 payload 索引失败" in caplog.text
    assert "doc_id" in caplog.text and "page" in caplog.text


def test_store_entries_excluded_by_default_and_deleted():
    from entries import group_entries

    store = make_store()
    doc = {"id": "d1", "filename": "a.pdf", "sha256": "s1", "pages": 2, "chunks": 2, "created_at": "t1"}
    chunks = [
        {"page": 13, "text": "CT-007 第一时间清点 / C9 中出\n中路展开", "kind": "detail", "codes": ["CT-007"]},
        {"page": 14, "text": "CT-007 第一时间清点 / C9 中出\n续", "kind": "detail", "codes": ["CT-007"]},
    ]
    store.upsert_document(doc, chunks, np.eye(512)[:2])
    entries = group_entries(chunks)
    assert len(entries) == 1
    assert store.upsert_entries(doc, entries, np.eye(512)[:1]) == 1

    pages_only = store.scroll_chunks()
    assert len(pages_only) == 2 and all(c["kind"] == "detail" for c in pages_only)
    all_chunks = store.scroll_chunks(include_entries=True)
    assert len(all_chunks) == 3
    entry = [c for c in all_chunks if c["kind"] == "entry"][0]
    assert entry["pages"] == [13, 14]
    assert entry["entry_code"] == "CT-007"
    assert entry["page_texts"]["14"].startswith("CT-007")

    from entries import ENTRY_SCHEMA_VERSION, entry_schema_current

    assert store.get_index_meta("entry_schema_version") == str(ENTRY_SCHEMA_VERSION)
    assert entry_schema_current(store) is True

    store.delete_entries("d1")
    assert len(store.scroll_chunks(include_entries=True)) == 2
    # 删除文档也会清掉其条目块
    store.upsert_entries(doc, entries, np.eye(512)[:1])
    assert store.delete_document("d1") is True
    assert store.scroll_chunks(include_entries=True) == []


def test_store_close_is_safe_to_call_twice():
    store = make_store()
    store.close()
    store.close()


def test_registry_migrates_legacy_db_and_adds_source_path(tmp_path):
    reg = tmp_path / "legacy.sqlite"
    db = sqlite3.connect(reg)
    db.execute(
        "CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, "
        "pages INTEGER NOT NULL, chunks INTEGER NOT NULL, created_at TEXT NOT NULL)"
    )
    db.execute("INSERT INTO documents VALUES ('old', 'old.pdf', 'sha-old', 3, 3, 't0')")
    db.commit()
    db.close()

    store = DocumentStore(url=str(tmp_path / "qdrant"), collection="mig_chunks", registry_path=str(reg))
    try:
        old = store.get_document("old")
        assert old is not None and old["filename"] == "old.pdf" and old["source_path"] is None
        version = store._db.execute(
            "SELECT version FROM schema_meta WHERE component = 'document_store'"
        ).fetchone()[0]
        assert version == 4
        assert old["owner_id"] == "legacy"
        assert store._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert store.set_source_path("old", "data/uploads/old.pdf") is True
        assert store.get_document("old")["source_path"] == "data/uploads/old.pdf"
    finally:
        store.close()


def test_ingest_records_custom_source_path(tmp_path):
    store = make_store()
    data = make_pdf("CT-001 custom source path")
    pdf = tmp_path / "custom.pdf"
    pdf.write_bytes(data)
    doc = ingest_pdf(
        data, "custom.pdf", "custom-doc", store, FakeEmbedModel(), save_file=False, source_path=str(pdf)
    )
    saved = store.get_document(doc["id"])
    assert saved is not None and saved["source_path"] == str(pdf)
    store.close()


def test_entry_schema_version_detects_mismatch(caplog):
    from entries import ENTRY_SCHEMA_VERSION, entry_schema_current

    store = make_store()
    store.set_index_meta("entry_schema_version", str(ENTRY_SCHEMA_VERSION))
    assert entry_schema_current(store) is True
    store.set_index_meta("entry_schema_version", "0")
    assert entry_schema_current(store) is False
    assert "rebuild-entries" in caplog.text
    store.close()


def test_parse_pdf_ocr_fallback_for_scanned_pdf(monkeypatch):
    import ingest

    img = Image.new("RGB", (400, 160), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    data = buf.getvalue()
    assert parse_pdf_text(data) == ""

    monkeypatch.setattr(ingest, "ocr_pil_image", lambda im: "CT-001 扫描页战术\n手枪局")
    chunks = parse_pdf(data)
    assert len(chunks) == 1 and chunks[0]["codes"] == ["CT-001"]
    assert "扫描页战术" in chunks[0]["text"]

    monkeypatch.setattr(ingest, "ocr_pil_image", lambda im: "")
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(data)


def parse_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    return (PdfReader(io.BytesIO(data)).pages[0].extract_text() or "").strip()
