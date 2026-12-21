import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from config import settings
from constants import EMBED_DIM, EMBED_MODEL, INDEX_SCHEMA_VERSION
from entries import ENTRY_SCHEMA_VERSION, entry_payload, entry_point_id
from proclock import cross_process_lock

logger = logging.getLogger("docqa.store")
DEFAULT_COLLECTION = "docqa_chunks"
PAYLOAD_INDEXES = (
    ("doc_id", PayloadSchemaType.KEYWORD),
    ("kind", PayloadSchemaType.KEYWORD),
    ("codes", PayloadSchemaType.KEYWORD),
    ("page", PayloadSchemaType.INTEGER),
)


class DuplicateDocumentError(Exception):
    def __init__(self, existing_id: str) -> None:
        super().__init__(f"文档已存在: {existing_id}")
        self.existing_id = existing_id


def point_id_for(doc_id: str, page: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docqa:{doc_id}:{page}"))


class DocumentStore:
    """Qdrant 向量存储 + SQLite 文档注册表 / 索引元数据。"""

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        client: QdrantClient | None = None,
        registry_path: str | None = None,
        verify_index: bool = True,
    ) -> None:
        self.url = url or settings.qdrant_url
        self.collection = collection or settings.qdrant_collection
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

        reg = registry_path or settings.docqa_registry
        self.registry_path = reg
        self._lock = threading.RLock()
        memory_db = reg == ":memory:" or self.url == ":memory:"
        if memory_db:
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            Path(reg).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(reg), timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        lock_ctx = nullcontext() if memory_db else cross_process_lock(f"{reg}.init")
        with lock_ctx:
            if not memory_db:
                try:
                    self._db.execute("PRAGMA journal_mode=WAL")
                except sqlite3.Error:
                    pass
            with self._lock:
                self._db.execute("PRAGMA busy_timeout=5000")
                self._migrate_registry()
        self.ensure_collection(verify_index=verify_index)

    # ---------- 注册表 schema 迁移 ----------
    def _migrate_registry(self) -> None:
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta (component TEXT PRIMARY KEY, version INTEGER NOT NULL)"
        )
        row = self._db.execute(
            "SELECT version FROM schema_meta WHERE component = 'document_store'"
        ).fetchone()
        version = int(row["version"]) if row else 0
        if version < 1:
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
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS index_meta (
                    collection TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (collection, key)
                )"""
            )
            version = 1
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('document_store', ?)",
                (version,),
            )
            self._db.commit()
        if version < 2:
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(documents)").fetchall()}
            if "source_path" not in cols:
                self._db.execute("ALTER TABLE documents ADD COLUMN source_path TEXT")
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('document_store', 2)"
            )
            self._db.commit()
        if version < 3:
            # v3：文档增加 owner_id 并改为 (owner_id, sha256) 唯一；同内容可由不同用户各自入库
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(documents)").fetchall()}
            has_source = "source_path" in cols
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS documents_v3 (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    source_path TEXT,
                    owner_id TEXT NOT NULL DEFAULT 'legacy',
                    UNIQUE(owner_id, sha256)
                )"""
            )
            source_expr = "source_path" if has_source else "NULL"
            self._db.execute(
                f"""INSERT OR REPLACE INTO documents_v3
                    (id, filename, sha256, pages, chunks, created_at, source_path, owner_id)
                    SELECT id, filename, sha256, pages, chunks, created_at, {source_expr}, 'legacy' FROM documents"""
            )
            self._db.execute("DROP TABLE documents")
            self._db.execute("ALTER TABLE documents_v3 RENAME TO documents")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS upload_watch_state (
                    path TEXT PRIMARY KEY,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT,
                    doc_id TEXT,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS service_locks (
                    name TEXT PRIMARY KEY,
                    holder TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )"""
            )
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('document_store', 3)"
            )
            self._db.commit()
        if version < 4:
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(documents)").fetchall()}
            if "tags" not in cols:
                self._db.execute("ALTER TABLE documents ADD COLUMN tags TEXT NOT NULL DEFAULT '[]'")
            if "folder" not in cols:
                self._db.execute("ALTER TABLE documents ADD COLUMN folder TEXT NOT NULL DEFAULT ''")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS document_shares (
                    doc_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    shared_with TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (doc_id, shared_with)
                )"""
            )
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('document_store', 4)"
            )
            self._db.commit()

    def get_index_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM index_meta WHERE collection = ? AND key = ?",
                (self.collection, key),
            ).fetchone()
        return row["value"] if row else None

    def set_index_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO index_meta(collection, key, value) VALUES (?,?,?)",
                (self.collection, key, value),
            )
            self._db.commit()

    # ---------- 多 worker 索引失效（共享 SQLite 中的 epoch） ----------
    def get_index_epoch(self) -> int:
        raw = self.get_index_meta("index_epoch")
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    def _bump_epoch_locked(self) -> int:
        row = self._db.execute(
            "SELECT value FROM index_meta WHERE collection = ? AND key = 'index_epoch'",
            (self.collection,),
        ).fetchone()
        try:
            current = int(row["value"]) if row else 0
        except (TypeError, ValueError):
            current = 0
        nxt = current + 1
        self._db.execute(
            "INSERT OR REPLACE INTO index_meta(collection, key, value) VALUES (?,?,?)",
            (self.collection, "index_epoch", str(nxt)),
        )
        return nxt

    def bump_index_epoch(self) -> int:
        with self._lock:
            epoch = self._bump_epoch_locked()
            self._db.commit()
        return epoch

    # ---------- 上传目录自动入库状态 / 多 worker 服务租约 ----------
    def watcher_get(self, path: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM upload_watch_state WHERE path = ?", (path,)
            ).fetchone()
        if row is None:
            return None
        return {
            "path": row["path"],
            "size": int(row["size"]),
            "mtime_ns": int(row["mtime_ns"]),
            "sha256": row["sha256"],
            "doc_id": row["doc_id"],
            "status": row["status"],
            "updated_at": row["updated_at"],
        }

    def watcher_mark(
        self,
        path: str,
        size: int,
        mtime_ns: int,
        *,
        sha256: str | None = None,
        doc_id: str | None = None,
        status: str = "seen",
    ) -> None:
        with self._lock:
            self._db.execute(
                """INSERT INTO upload_watch_state(path, size, mtime_ns, sha256, doc_id, status, updated_at)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(path) DO UPDATE SET
                     size=excluded.size, mtime_ns=excluded.mtime_ns, sha256=excluded.sha256,
                     doc_id=excluded.doc_id, status=excluded.status, updated_at=excluded.updated_at""",
                (
                    path,
                    int(size),
                    int(mtime_ns),
                    sha256,
                    doc_id,
                    status,
                    time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                ),
            )
            self._db.commit()

    def acquire_lease(self, name: str, holder: str, ttl_seconds: float = 30.0) -> bool:
        """跨 worker 抢租约（SQLite 原子 upsert）；成功返回 True。"""
        now = time.time()
        expires = now + max(1.0, ttl_seconds)
        with self._lock:
            cur = self._db.execute(
                """INSERT INTO service_locks(name, holder, expires_at) VALUES (?,?,?)
                   ON CONFLICT(name) DO UPDATE SET holder=excluded.holder, expires_at=excluded.expires_at
                   WHERE service_locks.expires_at < ? OR service_locks.holder = ?""",
                (name, holder, expires, now, holder),
            )
            self._db.commit()
            return cur.rowcount > 0

    def release_lease(self, name: str, holder: str) -> None:
        with self._lock:
            self._db.execute(
                "DELETE FROM service_locks WHERE name = ? AND holder = ?", (name, holder)
            )
            self._db.commit()

    # ---------- 集合 / 元数据 ----------
    def _collection_vector_size(self) -> int | None:
        try:
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            if isinstance(vectors, VectorParams):
                return int(vectors.size)
            if isinstance(vectors, dict) and vectors:
                first = next(iter(vectors.values()))
                return int(first.size)
        except Exception as exc:
            logger.warning("读取 Qdrant 集合信息失败 collection=%s: %s", self.collection, exc)
        return None

    def _ensure_payload_indexes(self) -> None:
        if not self._is_remote:
            return
        for field, schema in PAYLOAD_INDEXES:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as exc:
                logger.warning(
                    "创建 payload 索引失败 collection=%s field=%s: %s",
                    self.collection,
                    field,
                    exc,
                )

    def _expected_meta(self) -> dict[str, str]:
        return {
            "embed_model": EMBED_MODEL,
            "embed_dim": str(EMBED_DIM),
            "schema_version": str(INDEX_SCHEMA_VERSION),
        }

    def _ensure_index_meta(self) -> None:
        expected = self._expected_meta()
        with self._lock:
            rows = self._db.execute(
                "SELECT key, value FROM index_meta WHERE collection = ?",
                (self.collection,),
            ).fetchall()
            existing = {r["key"]: r["value"] for r in rows}
            if not existing:
                self._db.executemany(
                    "INSERT OR REPLACE INTO index_meta(collection, key, value) VALUES (?,?,?)",
                    [(self.collection, k, v) for k, v in expected.items()],
                )
                self._db.commit()
                return
            mismatches = [
                f"{k}: 索引={existing.get(k)!r} / 当前={v!r}"
                for k, v in expected.items()
                if existing.get(k) != v
            ]
            if mismatches:
                msg = (
                    f"索引元数据与当前配置不一致（collection={self.collection}）："
                    + "；".join(mismatches)
                    + "。请运行 `uv run python build_index.py --recreate` 后重新入库文档"
                )
                logger.error(msg)
                raise RuntimeError(msg)

    def ensure_collection(self, verify_index: bool = True) -> None:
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
            try:
                self.client.create_collection(
                    self.collection,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE),
                )
            except Exception:
                # 多 worker 同时启动时可能并发创建集合，只要集合最终存在即可继续
                if not self.client.collection_exists(self.collection):
                    raise
        if verify_index:
            size = self._collection_vector_size()
            if size is not None and size != EMBED_DIM:
                msg = (
                    f"Qdrant 集合 {self.collection} 向量维度为 {size}，"
                    f"当前模型 {EMBED_MODEL} 需要 {EMBED_DIM}；"
                    "请运行 `uv run python build_index.py --recreate` 后重建索引"
                )
                logger.error(msg)
                raise RuntimeError(msg)
        self._ensure_payload_indexes()
        if verify_index:
            self._ensure_index_meta()

    def recreate_collection(self) -> None:
        """删除当前集合、文档注册表与索引元数据（会话表保留），用于换模型/重建索引。"""
        with self._lock:
            if self.client.collection_exists(self.collection):
                self.client.delete_collection(self.collection)
            self._db.execute("DELETE FROM index_meta WHERE collection = ?", (self.collection,))
            self._db.execute("DELETE FROM documents")
            self._db.execute("DELETE FROM document_shares")
            self._db.execute("DELETE FROM upload_watch_state")
            self._db.commit()
        self.ensure_collection(verify_index=True)
        self.bump_index_epoch()

    # ---------- 文档注册表 ----------
    @staticmethod
    def _doc(row: sqlite3.Row) -> dict:
        keys = row.keys()
        tags: list[str] = []
        if "tags" in keys and row["tags"]:
            try:
                parsed = json.loads(row["tags"])
                if isinstance(parsed, list):
                    tags = [str(x) for x in parsed if str(x).strip()]
            except Exception:
                tags = []
        return {
            "id": row["id"],
            "filename": row["filename"],
            "pages": row["pages"],
            "chunks": row["chunks"],
            "created_at": row["created_at"],
            "source_path": row["source_path"] if "source_path" in keys else None,
            "owner_id": row["owner_id"] if "owner_id" in keys else "legacy",
            "tags": tags,
            "folder": str(row["folder"] or "") if "folder" in keys else "",
            "shared": False,
        }

    def update_document_meta(
        self,
        doc_id: str,
        owner_id: str,
        *,
        filename: str | None = None,
        tags: list[str] | None = None,
        folder: str | None = None,
    ) -> dict | None:
        """更新文档文件名（同步 Qdrant payload）、标签与文件夹；仅所有者可操作。"""
        with self._lock:
            existing = self.get_document(doc_id, owner_id)
            if existing is None:
                return None
            fields: list[str] = []
            vals: list[object] = []
            new_filename = existing["filename"]
            if filename is not None:
                clean = filename.strip().replace("\\", "/").split("/")[-1]
                if not clean or len(clean) > 200:
                    raise ValueError("文件名不能为空且不超过 200 字")
                new_filename = clean
                fields.append("filename = ?")
                vals.append(clean)
            if tags is not None:
                clean_tags = [str(t).strip()[:32] for t in tags if str(t).strip()]
                clean_tags = list(dict.fromkeys(clean_tags))[:12]
                fields.append("tags = ?")
                vals.append(json.dumps(clean_tags, ensure_ascii=False))
            if folder is not None:
                clean_folder = folder.strip()[:80]
                fields.append("folder = ?")
                vals.append(clean_folder)
            if not fields:
                return existing
            vals.append(doc_id)
            try:
                self._db.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", vals)
                if filename is not None and new_filename != existing["filename"]:
                    try:
                        self.client.set_payload(
                            collection_name=self.collection,
                            payload={"filename": new_filename},
                            points=self._doc_filter(doc_id),
                            wait=True,
                        )
                    except Exception:
                        logger.warning("更新 Qdrant payload 文件名失败 doc_id=%s", doc_id, exc_info=True)
                        raise
                self._bump_epoch_locked()
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_document(doc_id, owner_id)

    def share_document(self, doc_id: str, owner_id: str, shared_with: str) -> bool:
        """所有者把文档只读共享给指定 user_id。"""
        with self._lock:
            if self.get_document(doc_id, owner_id) is None or shared_with == owner_id:
                return False
            self._db.execute(
                "INSERT OR IGNORE INTO document_shares(doc_id, owner_id, shared_with, created_at) VALUES (?,?,?,?)",
                (doc_id, owner_id, shared_with, time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())),
            )
            self._db.commit()
        return True

    def unshare_document(self, doc_id: str, owner_id: str, shared_with: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "DELETE FROM document_shares WHERE doc_id = ? AND owner_id = ? AND shared_with = ?",
                (doc_id, owner_id, shared_with),
            )
            self._db.commit()
        return cur.rowcount > 0

    def list_document_shares(self, doc_id: str, owner_id: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM document_shares WHERE doc_id = ? AND owner_id = ? ORDER BY created_at",
                (doc_id, owner_id),
            ).fetchall()
        return [
            {"doc_id": r["doc_id"], "shared_with": r["shared_with"], "created_at": r["created_at"]}
            for r in rows
        ]

    def list_accessible_documents(self, user_id: str) -> list[dict]:
        owned = self.list_documents(owner_id=user_id)
        with self._lock:
            rows = self._db.execute(
                "SELECT d.* FROM documents d JOIN document_shares s ON s.doc_id = d.id "
                "WHERE s.shared_with = ? ORDER BY d.created_at, d.id",
                (user_id,),
            ).fetchall()
        shared_docs = []
        for r in rows:
            doc = self._doc(r)
            doc["shared"] = True
            shared_docs.append(doc)
        return owned + shared_docs

    def get_accessible_document(self, doc_id: str, user_id: str, *, write: bool = False) -> dict | None:
        doc = self.get_document(doc_id, user_id)
        if doc is not None:
            return doc
        if write:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT d.* FROM documents d JOIN document_shares s ON s.doc_id = d.id "
                "WHERE d.id = ? AND s.shared_with = ?",
                (doc_id, user_id),
            ).fetchone()
        if row is None:
            return None
        doc = self._doc(row)
        doc["shared"] = True
        return doc

    def set_source_path(self, doc_id: str, source_path: str | None) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE documents SET source_path = ? WHERE id = ?",
                (source_path, doc_id),
            )
            self._db.commit()
        return cur.rowcount > 0

    def list_documents(self, owner_id: str | None = None) -> list[dict]:
        with self._lock:
            if owner_id is None:
                rows = self._db.execute("SELECT * FROM documents ORDER BY created_at, id").fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM documents WHERE owner_id = ? ORDER BY created_at, id",
                    (owner_id,),
                ).fetchall()
        return [self._doc(r) for r in rows]

    def get_document(self, doc_id: str, owner_id: str | None = None) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return None
        doc = self._doc(row)
        if owner_id is not None and doc["owner_id"] != owner_id:
            return None
        return doc

    def find_by_sha(self, sha256: str, owner_id: str | None = None) -> dict | None:
        with self._lock:
            if owner_id is None:
                row = self._db.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            else:
                row = self._db.execute(
                    "SELECT * FROM documents WHERE sha256 = ? AND owner_id = ?",
                    (sha256, owner_id),
                ).fetchone()
        return self._doc(row) if row else None

    def available_doc_id(self, base: str, owner_id: str) -> str:
        """为新文档选取全局唯一 doc_id：优先内容哈希前 10 位，被其他用户占用时带用户后缀。"""
        existing = self.get_document(base)
        if existing is None or existing["owner_id"] == owner_id:
            return base
        suffix = "".join(ch for ch in owner_id[-6:] if ch.isalnum()) or "user"
        candidate = f"{base}-{suffix}"
        n = 2
        while True:
            row = self.get_document(candidate)
            if row is None or row["owner_id"] == owner_id:
                return candidate
            candidate = f"{base}-{suffix}-{n}"
            n += 1

    def claim_legacy_docs(self, owner_id: str) -> int:
        """首个账号接管升级前/目录扫描预入库的无主文档（owner_id='legacy'）。"""
        with self._lock:
            cur = self._db.execute(
                "UPDATE documents SET owner_id = ? WHERE owner_id = 'legacy'", (owner_id,)
            )
            if cur.rowcount:
                self._bump_epoch_locked()
            self._db.commit()
        return cur.rowcount

    # ---------- 向量写入 / 删除（失败时回滚旧点） ----------
    def _doc_filter(self, doc_id: str) -> Filter:
        return Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])

    def _fetch_document_points(self, doc_id: str) -> list[PointStruct]:
        points: list[PointStruct] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=self._doc_filter(doc_id),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for rec in records:
                vector = rec.vector
                if vector is None:
                    continue
                points.append(PointStruct(id=rec.id, vector=cast(Any, vector), payload=rec.payload or {}))
            if offset is None:
                break
        return points

    def _delete_doc_points(self, doc_id: str) -> None:
        self.client.delete(
            wait=True,
            collection_name=self.collection,
            points_selector=models.FilterSelector(filter=self._doc_filter(doc_id)),
        )

    def _entry_filter(self, doc_id: str) -> Filter:
        return Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="kind", match=MatchValue(value="entry")),
            ]
        )

    def _fetch_entry_points(self, doc_id: str) -> list[PointStruct]:
        points: list[PointStruct] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=self._entry_filter(doc_id),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for rec in records:
                if rec.vector is not None:
                    points.append(PointStruct(id=rec.id, vector=cast(Any, rec.vector), payload=rec.payload or {}))
            if offset is None:
                break
        return points

    def delete_entries(self, doc_id: str) -> None:
        with self._lock:
            self.client.delete(
                wait=True,
                collection_name=self.collection,
                points_selector=models.FilterSelector(filter=self._entry_filter(doc_id)),
            )
            self._bump_epoch_locked()
            self._db.commit()

    def upsert_entries(self, doc: dict, entries: list[dict], vectors) -> int:
        """写入条目级父块（kind=entry）；失败时回滚旧条目点并抛出异常。"""
        doc_id = doc["id"]
        points: list[PointStruct] = []
        for entry, vector in zip(entries, vectors):
            points.append(
                PointStruct(
                    id=entry_point_id(doc_id, entry["code"]),
                    vector=[float(x) for x in vector],
                    payload=entry_payload(doc, entry),
                )
            )
        with self._lock:
            old_points = self._fetch_entry_points(doc_id)
            try:
                self.delete_entries(doc_id)
                for i in range(0, len(points), 64):
                    self.client.upsert(collection_name=self.collection, points=points[i : i + 64], wait=True)
            except Exception:
                logger.exception("写入条目块失败，回滚旧条目 doc_id=%s", doc_id)
                try:
                    self.delete_entries(doc_id)
                    for i in range(0, len(old_points), 64):
                        self.client.upsert(collection_name=self.collection, points=old_points[i : i + 64], wait=True)
                except Exception:
                    logger.exception("回滚旧条目块失败 doc_id=%s", doc_id)
                raise
            if points:
                self.set_index_meta("entry_schema_version", str(ENTRY_SCHEMA_VERSION))
            self.bump_index_epoch()
        return len(points)

    def _restore_points(self, doc_id: str, old_points: list[PointStruct]) -> None:
        try:
            self._delete_doc_points(doc_id)
            for i in range(0, len(old_points), 64):
                self.client.upsert(
                    collection_name=self.collection,
                    points=old_points[i : i + 64],
                    wait=True,
                )
        except Exception:
            logger.exception("回滚文档旧向量失败 doc_id=%s", doc_id)

    def upsert_document(self, doc: dict, chunks: list[dict], vectors) -> dict:
        doc_id = doc["id"]
        sha = doc["sha256"]
        owner_id = doc.get("owner_id") or "legacy"
        with self._lock:
            other = self.find_by_sha(sha, owner_id)
            if other and other["id"] != doc_id:
                raise DuplicateDocumentError(other["id"])
            old_points = self._fetch_document_points(doc_id)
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
            try:
                self._delete_doc_points(doc_id)
                for i in range(0, len(points), 64):
                    self.client.upsert(collection_name=self.collection, points=points[i : i + 64], wait=True)
            except Exception:
                logger.exception("写入 Qdrant 失败，回滚旧向量 doc_id=%s", doc_id)
                self._restore_points(doc_id, old_points)
                raise
            try:
                self._db.execute(
                    "INSERT OR REPLACE INTO documents"
                    "(id, filename, sha256, pages, chunks, created_at, source_path, owner_id) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        doc_id,
                        doc["filename"],
                        sha,
                        doc["pages"],
                        doc["chunks"],
                        doc["created_at"],
                        doc.get("source_path"),
                        owner_id,
                    ),
                )
                self._bump_epoch_locked()
                self._db.commit()
            except Exception:
                logger.exception("写入文档注册表失败，回滚向量 doc_id=%s", doc_id)
                try:
                    self._db.rollback()
                except sqlite3.Error:
                    pass
                self._restore_points(doc_id, old_points)
                raise
        saved = self.get_document(doc_id)
        if saved is None:
            raise RuntimeError(f"写入后未找到文档注册信息: {doc_id}")
        return saved

    def delete_document(self, doc_id: str, owner_id: str | None = None) -> bool:
        with self._lock:
            existing = self.get_document(doc_id, owner_id)
            if not existing:
                return False
            old_points = self._fetch_document_points(doc_id)
            self._delete_doc_points(doc_id)
            try:
                self._db.execute("DELETE FROM document_shares WHERE doc_id = ?", (doc_id,))
                self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                self._bump_epoch_locked()
                self._db.commit()
            except Exception:
                logger.exception("删除文档注册表失败，回滚向量 doc_id=%s", doc_id)
                try:
                    self._db.rollback()
                except sqlite3.Error:
                    pass
                self._restore_points(doc_id, old_points)
                raise
        return True

    def ping(self) -> bool:
        """就绪检查：Qdrant 可访问且 SQLite 可查询。"""
        self.client.get_collections()
        with self._lock:
            self._db.execute("SELECT 1").fetchone()
        return True

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except Exception:
                logger.debug("关闭 SQLite 失败", exc_info=True)
        try:
            close = getattr(self.client, "close", None)
            if callable(close):
                close()
        except Exception:
            logger.debug("关闭 Qdrant 客户端失败", exc_info=True)

    # ---------- 读取 / 检索 ----------
    def scroll_chunks(self, doc_id: str | None = None, include_entries: bool = False) -> list[dict]:
        flt = self._doc_filter(doc_id) if doc_id else None
        with self._lock:
            owners = {
                r["id"]: r["owner_id"]
                for r in self._db.execute("SELECT id, owner_id FROM documents").fetchall()
            }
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
                kind = pl.get("kind", "detail")
                if kind == "entry" and not include_entries:
                    continue
                chunks.append(
                    {
                        "id": str(p.id),
                        "doc_id": pl.get("doc_id", ""),
                        "filename": pl.get("filename", ""),
                        "page": pl.get("page", 0),
                        "pages": pl.get("pages") or [pl.get("page", 0)],
                        "kind": kind,
                        "text": pl.get("text", ""),
                        "codes": pl.get("codes", []),
                        "entry_code": pl.get("entry_code", ""),
                        "entry_title": pl.get("entry_title", ""),
                        "page_texts": pl.get("page_texts") or {},
                        "owner_id": pl.get("owner_id") or owners.get(pl.get("doc_id", ""), "legacy"),
                    }
                )
            if offset is None:
                break
        chunks.sort(key=lambda c: (c["doc_id"], c["page"], c["kind"]))
        return chunks

    def get_page(self, doc_id: str, page: int) -> dict | None:
        flt = Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="page", match=MatchValue(value=page)),
            ],
            must_not=[
                FieldCondition(key="kind", match=MatchValue(value="entry")),
            ],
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
        doc_ids: list[str] | None = None,
    ) -> list[dict]:
        must: list[Any] = []
        must_not: list[Any] = []
        if doc_id:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        elif doc_ids is not None:
            if not doc_ids:
                return []
            must.append(FieldCondition(key="doc_id", match=MatchAny(any=sorted(doc_ids))))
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
