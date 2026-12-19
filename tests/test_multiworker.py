import time

from rag import Retriever
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf


def _retriever(store: DocumentStore) -> Retriever:
    r = Retriever.__new__(Retriever)
    r.store = store
    r.model = FakeEmbedModel()
    r.top_k = 4
    r.dense_top_n = 20
    r.rerank_top_n = 15
    r.reranker = None
    r._epoch = None
    r.refresh()
    return r


def test_index_epoch_syncs_retrievers_across_workers():
    store = DocumentStore(url=":memory:", collection="mw_chunks", registry_path=":memory:")
    worker_a = _retriever(store)
    worker_b = _retriever(store)
    assert worker_a.chunks == [] and worker_b.chunks == []

    from ingest import ingest_pdf

    data = make_pdf("CT-001 shared map")
    doc = ingest_pdf(data, "shared.pdf", "mw-doc", store, FakeEmbedModel(), save_file=False, owner_id="u1")
    epoch_after_ingest = store.get_index_epoch()
    assert epoch_after_ingest >= 1

    # worker A 主动刷新，worker B 在下一次请求前检测 epoch 自动刷新
    worker_a.refresh()
    assert {c["doc_id"] for c in worker_a.chunks} == {doc["id"]}
    assert worker_b.chunks == []
    assert worker_b.refresh_if_stale() is True
    assert {c["doc_id"] for c in worker_b.chunks} == {doc["id"]}
    assert worker_b.refresh_if_stale() is False

    # 删除文档后其他 worker 也能感知并清空缓存
    assert store.delete_document(doc["id"], "u1") is True
    assert worker_b.refresh_if_stale() is True
    assert worker_b.chunks == []
    store.close()


def test_service_lease_is_exclusive_and_expires():
    store = DocumentStore(url=":memory:", collection="lease_chunks", registry_path=":memory:")
    assert store.acquire_lease("job", "w1", ttl_seconds=30) is True
    assert store.acquire_lease("job", "w1", ttl_seconds=30) is True  # 同一 holder 可续租
    assert store.acquire_lease("job", "w2", ttl_seconds=30) is False
    store.release_lease("job", "w1")
    assert store.acquire_lease("job", "w2", ttl_seconds=1) is True
    # 极短租约过期后其他 holder 可接管
    time.sleep(1.1)
    assert store.acquire_lease("job", "w3", ttl_seconds=1) is True
    store.close()


def test_recreate_collection_clears_documents_and_watch_state():
    store = DocumentStore(url=":memory:", collection="recreate_chunks", registry_path=":memory:")
    store.watcher_mark("data/uploads/a.pdf", 10, 1, status="imported", doc_id="d1")
    assert store.watcher_get("data/uploads/a.pdf") is not None
    store.recreate_collection()
    assert store.list_documents() == []
    assert store.watcher_get("data/uploads/a.pdf") is None
    assert store.get_index_epoch() >= 1
    store.close()


def test_refresh_if_stale_noop_for_store_without_epoch():
    class LegacyStore:
        def scroll_chunks(self, include_entries=False):
            return [{"id": "x", "doc_id": "d", "page": 1, "kind": "detail", "text": "t"}]

    r = Retriever.__new__(Retriever)
    r.store = LegacyStore()
    r.model = FakeEmbedModel()
    r.top_k = 4
    r.dense_top_n = 20
    r.rerank_top_n = 15
    r.reranker = None
    r._epoch = None
    r.refresh()
    assert r.refresh_if_stale() is False
