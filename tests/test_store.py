import hashlib
import io

import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ingest import doc_id_from_bytes, extract_codes, ingest_pdf, parse_pdf
from store import DocumentStore, DuplicateDocumentError


class FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return np.array([[1.0] + [0.0] * 511 for _ in texts], dtype=float)


def make_pdf(text: str) -> bytes:
    w = PdfWriter()
    page = w.add_blank_page(width=300, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = w._add_object(stream)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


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
