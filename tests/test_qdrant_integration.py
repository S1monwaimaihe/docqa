import os
import uuid

import numpy as np
import pytest

from store import DocumentStore

QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL")
pytestmark = pytest.mark.skipif(not QDRANT_TEST_URL, reason="QDRANT_TEST_URL 未设置，跳过真实 Qdrant 集成测试")


def test_remote_qdrant_roundtrip_update_meta_and_recreate(tmp_path):
    collection = f"docqa_it_{uuid.uuid4().hex[:8]}"
    store = DocumentStore(
        url=QDRANT_TEST_URL,
        collection=collection,
        registry_path=str(tmp_path / "registry.sqlite"),
    )
    try:
        doc = {
            "id": "it-doc",
            "filename": "it.pdf",
            "sha256": "sha-1",
            "pages": 2,
            "chunks": 2,
            "created_at": "2026-12-18T00:00:00+00:00",
        }
        chunks = [
            {"page": 1, "text": "CT-001 手枪局 Navi", "kind": "detail", "codes": ["CT-001"]},
            {"page": 2, "text": "战术目录 CT-001", "kind": "toc", "codes": ["CT-001"]},
        ]
        vecs = np.eye(512)[:2]
        store.upsert_document(doc, chunks, vecs)
        assert [d["id"] for d in store.list_documents()] == ["it-doc"]
        assert len(store.scroll_chunks("it-doc")) == 2

        hits = store.search_dense(vecs[0], limit=5, doc_id="it-doc", kinds=["detail"], codes=["CT-001"])
        assert len(hits) == 1 and hits[0]["payload"]["page"] == 1
        page = store.get_page("it-doc", 1)
        assert page is not None and page["text"] == "CT-001 手枪局 Navi"

        # 重入库同一 doc_id：旧点先删后写，不能残留第 2 页
        doc2 = {**doc, "sha256": "sha-2", "chunks": 1}
        store.upsert_document(doc2, [chunks[0]], vecs[:1])
        remaining = store.scroll_chunks("it-doc")
        assert len(remaining) == 1 and remaining[0]["page"] == 1

        # 元数据不一致必须报错；recreate 后清空并可再次写入元数据
        store._db.execute(
            "UPDATE index_meta SET value = 'other-model' WHERE collection = ? AND key = 'embed_model'",
            (collection,),
        )
        store._db.commit()
        with pytest.raises(RuntimeError, match="索引元数据与当前配置不一致"):
            store.ensure_collection()
        store.recreate_collection()
        assert store.list_documents() == []
        assert store.scroll_chunks() == []
    finally:
        try:
            if store.client.collection_exists(collection):
                store.client.delete_collection(collection)
        except Exception:
            pass
        store.close()
