import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, PayloadSchemaType, PointStruct, VectorParams

EMBED_DIM = 512
DEFAULT_COLLECTION = "docqa_chunks"


class DuplicateDocumentError(Exception):
    def __init__(self, existing_id: str) -> None:
        super().__init__(f"文档已存在: {existing_id}")
        self.existing_id = existing_id


def point_id_for(doc_id: str, page: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docqa:{doc_id}:{page}"))


class DocumentStore:
    """Qdrant 向量存储 + SQLite 文档注册表。"""

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        client: QdrantClient | None = None,
        registry_path: str | None = None,
    ) -> None:
        self.url = url or os.environ.get("QDRANT_URL", "http://localhost:6333")
        self.collection = collection or os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION)
        if client is not None:
            self.client = client
            self._is_remote = False
        elif self.url in (":memory:", "memory") or self.url.startswith("memory"):
            self.client = QdrantClient(":memory:")
            self._is_remote = False
        elif self.url.startswith(("http://", "https://")):
            self.client = QdrantClient(url=self.url, timeout=30)
            self._is_remote = True
        else:
            Path(self.url).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=self.url)
            self._is_remote = False

        reg = registry_path or os.environ.get("DOCQA_REGISTRY", "data/registry.sqlite")
        self.registry_path = reg
        self._lock = threading.RLock()
        if reg == ":memory:" or self.url == ":memory:":
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            Path(reg).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(reg), timeout=10, check_same_thread=False)
            try:
                self._db.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            self._db.commit()
        self.ensure_collection()

    def ensure_collection(self) -> None:
        if self._is_remote:
            for attempt in range(20):
                try:
                    self.client.get_collections()
                    break
                except Exception:
                    if attempt == 19:
                        raise
                    time.sleep(1)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE),
            )
        if not self._is_remote:
            return
        for field in ("doc_id", "kind", "codes"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass
        try:
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="page",
                field_schema=PayloadSchemaType.INTEGER,
            )
        except Exception:
            pass

    # ---------- 文档注册表 ----------
    @staticmethod
    def _doc(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "pages": row["pages"],
            "chunks": row["chunks"],
            "created_at": row["created_at"],
        }

    def list_documents(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM documents ORDER BY created_at, id").fetchall()
        return [self._doc(r) for r in rows]

    def get_document(self, doc_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._doc(row) if row else None

    def find_by_sha(self, sha256: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return self._doc(row) if row else None

    # ---------- 向量写入 / 删除 ----------
    def upsert_document(self, doc: dict, chunks: list[dict], vectors) -> dict:
        doc_id = doc["id"]
        sha = doc["sha256"]
        with self._lock:
            other = self.find_by_sha(sha)
            if other and other["id"] != doc_id:
                raise DuplicateDocumentError(other["id"])
            self.client.delete(
                wait=True,
                collection_name=self.collection,
                points_selector=models.FilterSelector(
                    filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
                ),
            )
            points = []
            for chunk, vector in zip(chunks, vectors):
                payload = {
                    "doc_id": doc_id,
                    "filename": doc["filename"],
                    "page": chunk["page"],
                    "kind": chunk.get("kind", "detail"),
                    "text": chunk["text"],
                    "codes": chunk.get("codes", []),
                }
                points.append(
                    PointStruct(
                        id=point_id_for(doc_id, chunk["page"]),
                        vector=[float(x) for x in vector],
                        payload=payload,
                    )
                )
            for i in range(0, len(points), 64):
                self.client.upsert(collection_name=self.collection, points=points[i : i + 64], wait=True)
            self._db.execute(
                "INSERT OR REPLACE INTO documents(id, filename, sha256, pages, chunks, created_at) VALUES (?,?,?,?,?,?)",
                (doc_id, doc["filename"], sha, doc["pages"], doc["chunks"], doc["created_at"]),
            )
            self._db.commit()
        return self.get_document(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            existing = self.get_document(doc_id)
            if not existing:
                return False
            self.client.delete(
                wait=True,
                collection_name=self.collection,
                points_selector=models.FilterSelector(
                    filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
                ),
            )
            self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self._db.commit()
        return True

    # ---------- 读取 / 检索 ----------
    def scroll_chunks(self, doc_id: str | None = None) -> list[dict]:
        flt = None
        if doc_id:
            flt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        chunks: list[dict] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=flt,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                chunks.append(
                    {
                        "id": str(p.id),
                        "doc_id": pl.get("doc_id", ""),
                        "filename": pl.get("filename", ""),
                        "page": pl.get("page", 0),
                        "kind": pl.get("kind", "detail"),
                        "text": pl.get("text", ""),
                        "codes": pl.get("codes", []),
                    }
                )
            if offset is None:
                break
        chunks.sort(key=lambda c: (c["doc_id"], c["page"]))
        return chunks

    def get_page(self, doc_id: str, page: int) -> dict | None:
        flt = Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="page", match=MatchValue(value=page)),
            ]
        )
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=flt,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        pl = points[0].payload or {}
        return {
            "doc_id": pl.get("doc_id", doc_id),
            "filename": pl.get("filename", ""),
            "page": pl.get("page", page),
            "text": pl.get("text", ""),
        }

    def search_dense(
        self,
        query_vector,
        limit: int = 20,
        doc_id: str | None = None,
        kinds: list[str] | None = None,
        exclude_kinds: list[str] | None = None,
        codes: list[str] | None = None,
    ) -> list[dict]:
        must = []
        must_not = []
        if doc_id:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        if codes:
            must.append(FieldCondition(key="codes", match=MatchAny(any=sorted(codes))))
        if kinds:
            must.append(FieldCondition(key="kind", match=MatchAny(any=sorted(kinds))))
        if exclude_kinds:
            must_not.append(FieldCondition(key="kind", match=MatchAny(any=sorted(exclude_kinds))))
        flt = Filter(must=must or None, must_not=must_not or None) if (must or must_not) else None
        resp = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in query_vector],
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [
            {"id": str(p.id), "score": float(p.score), "payload": p.payload or {}}
            for p in resp.points
        ]
