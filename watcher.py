from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path

from config import settings
from ingest import UPLOAD_DIR, ingest_pdf
from metrics import metrics

logger = logging.getLogger("docqa.watcher")


def _resolve_owner(store, users) -> str:
    """自动入库归属：AUTO_INGEST_OWNER（user_id/用户名）→ 首个管理员 → legacy。"""
    configured = (settings.auto_ingest_owner or "").strip()
    if configured and users is not None:
        user = users.get_user(configured) or users.get_by_username(configured)
        if user is not None:
            return str(user["id"])
        logger.warning("AUTO_INGEST_OWNER=%s 不存在，回退首个管理员", configured)
    if users is not None:
        admin = users.first_admin()
        if admin is not None:
            return str(admin["id"])
    return "legacy"


class UploadWatcher:
    """轮询 data/uploads 中的 PDF 并自动入库；多 worker 通过 SQLite 租约仅让一个进程扫描。"""

    def __init__(
        self,
        retriever,
        users,
        upload_dir: Path | None = None,
        interval: float | None = None,
        ingest_lock: threading.Lock | None = None,
    ) -> None:
        self.retriever = retriever
        self.users = users
        self.upload_dir = Path(upload_dir or UPLOAD_DIR)
        self.interval = float(settings.upload_watch_interval if interval is None else interval)
        self._ingest_lock = ingest_lock or threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._holder = f"{os.getpid()}-{threading.get_ident()}"

    def start(self) -> None:
        if self.interval <= 0 or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._run, name="docqa-upload-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, min(self.interval, 5.0)))

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                ingested = self.scan_once()
                if ingested:
                    logger.info("自动入库 %d 个 PDF: %s", len(ingested), [d.get("filename") for d in ingested])
            except Exception:
                logger.exception("扫描上传目录失败")

    def scan_once(self) -> list[dict]:
        store = getattr(self.retriever, "store", None)
        if store is None or not self.upload_dir.is_dir():
            return []
        lease_ok = True
        lease_ttl = max(300.0, self.interval * 3)
        if hasattr(store, "acquire_lease"):
            lease_ok = store.acquire_lease("upload_watcher", self._holder, ttl_seconds=lease_ttl)
        if not lease_ok:
            return []
        ingested: list[dict] = []
        try:
            owner = _resolve_owner(store, self.users)
            try:
                paths = sorted(p for p in self.upload_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
            except OSError:
                return []
            for path in paths:
                try:
                    # 每个文件前续租，避免超大 PDF 入库超过租约 TTL 被其他 worker 抢占
                    if hasattr(store, "acquire_lease"):
                        store.acquire_lease("upload_watcher", self._holder, ttl_seconds=lease_ttl)
                    self._process_file(store, owner, path, ingested)
                except Exception as exc:
                    logger.warning("自动入库文件失败 %s: %s", path.name, exc)
                    metrics.record_watcher(error=True)
                    try:
                        st = path.stat()
                        store.watcher_mark(str(path), st.st_size, st.st_mtime_ns, status="error")
                    except Exception:
                        pass
            if ingested:
                try:
                    self.retriever.refresh()
                except Exception:
                    logger.exception("自动入库后刷新检索失败")
        finally:
            if hasattr(store, "release_lease"):
                store.release_lease("upload_watcher", self._holder)
        return ingested

    def _process_file(self, store, owner: str, path: Path, ingested: list[dict]) -> None:
        with self._ingest_lock:
            try:
                st = path.stat()
            except OSError:
                return
            key = str(path)
            state = store.watcher_get(key) if hasattr(store, "watcher_get") else None
            if state and state["size"] == st.st_size and state["mtime_ns"] == st.st_mtime_ns:
                return
            # 已入库文档的规范副本（{doc_id}.pdf）直接跳过，无需读取大文件
            existing_by_stem = store.get_document(path.stem)
            if existing_by_stem is not None and existing_by_stem["id"] == path.stem:
                store.watcher_mark(key, st.st_size, st.st_mtime_ns, doc_id=path.stem, status="canonical")
                return
            data = path.read_bytes()
            if not data or b"%PDF-" not in data[:1024]:
                store.watcher_mark(key, st.st_size, st.st_mtime_ns, status="invalid")
                return
            sha = hashlib.sha256(data).hexdigest()
            if state and state.get("sha256") == sha:
                state_doc = state.get("doc_id")
                same_doc_alive = bool(state_doc) and store.get_document(state_doc) is not None
                if state["status"] != "imported" or same_doc_alive:
                    store.watcher_mark(
                        key, st.st_size, st.st_mtime_ns, sha256=sha, doc_id=state_doc, status=state["status"]
                    )
                    return
                # 文档已删除且文件被重新触碰：视为重新投放，继续入库
                state = None
            existing = store.find_by_sha(sha, owner)
            if existing is not None:
                store.watcher_mark(
                    key, st.st_size, st.st_mtime_ns, sha256=sha, doc_id=existing["id"], status="duplicate"
                )
                return
            doc_id = store.available_doc_id(sha[:10], owner)
            doc = ingest_pdf(
                data,
                path.name,
                doc_id,
                store,
                self.retriever.model,
                save_file=True,
                replace=False,
                owner_id=owner,
            )
            store.watcher_mark(key, st.st_size, st.st_mtime_ns, sha256=sha, doc_id=doc_id, status="imported")
            metrics.record_watcher()
            ingested.append(doc)


def main() -> None:
    import argparse
    import json

    from auth import UserStore
    from rag import Retriever

    parser = argparse.ArgumentParser(description="扫描 data/uploads 自动入库 PDF")
    parser.add_argument("--once", action="store_true", help="只扫描一次后退出")
    parser.add_argument("--interval", type=float, default=None, help="轮询间隔秒（默认 settings）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    retriever = Retriever()
    users = UserStore()
    watcher = UploadWatcher(retriever, users, interval=args.interval)
    if args.once:
        docs = watcher.scan_once()
        print(json.dumps({"ingested": [{"id": d.get("id"), "filename": d.get("filename")} for d in docs]}, ensure_ascii=False))
    else:
        try:
            while True:
                time.sleep(max(1.0, watcher.interval or 10.0))
                docs = watcher.scan_once()
                if docs:
                    print(f"ingested: {[d.get('filename') for d in docs]}", flush=True)
        except KeyboardInterrupt:
            pass
    retriever.close()
    users.close()


if __name__ == "__main__":
    main()
