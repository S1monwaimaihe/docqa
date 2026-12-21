"""从 backup.py 产物恢复 data/ 与 Qdrant；恢复前请先停止 docqa 服务（Qdrant 保持运行）。"""

import argparse
import json
import shutil
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _sqlite_restore(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src), timeout=10)
    dst_conn = sqlite3.connect(str(dst), timeout=10)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def restore_qdrant_snapshot(
    base_url: str,
    collection: str,
    snapshot_path: Path,
    recreate: bool = False,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    if recreate:
        req = urllib.request.Request(f"{base}/collections/{collection}", method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
    boundary = "----docqaRestoreBoundary"
    content = snapshot_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="snapshot"; filename="{snapshot_path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        f"{base}/collections/{collection}/snapshots/upload?priority=snapshot",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def restore_data(
    backup_dir: Path | str,
    data_dir: Path | str = "data",
    qdrant_url: str = "http://127.0.0.1:6333",
    collection: str | None = None,
    include_qdrant: bool = True,
    recreate_qdrant: bool = False,
    clean_uploads: bool = False,
    sqlite_dir: Path | str | None = None,
) -> dict[str, Any]:
    backup = Path(backup_dir)
    data = Path(data_dir)
    sqlite_root = Path(sqlite_dir) if sqlite_dir else data
    manifest = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
    data.mkdir(parents=True, exist_ok=True)
    restored_sqlite: list[str] = []
    for item in manifest.get("sqlite_files", []):
        src = backup / item["name"]
        if not src.is_file():
            raise FileNotFoundError(f"备份缺少 SQLite 文件: {src}")
        _sqlite_restore(src, sqlite_root / item["name"])
        restored_sqlite.append(item["name"])
    restored_uploads = 0
    uploads_dst = data / "uploads"
    if clean_uploads and uploads_dst.exists():
        shutil.rmtree(uploads_dst)
    uploads_dst.mkdir(parents=True, exist_ok=True)
    for item in manifest.get("uploads", []):
        src = backup / "uploads" / item["name"]
        if not src.is_file():
            raise FileNotFoundError(f"备份缺少上传文件: {src}")
        shutil.copy2(src, uploads_dst / item["name"])
        restored_uploads += 1
    restored_source_pdfs = 0
    for item in manifest.get("source_pdfs", []):
        src = backup / "source_pdfs" / item["name"]
        if not src.is_file():
            raise FileNotFoundError(f"备份缺少源 PDF: {src}")
        shutil.copy2(src, data / item["name"])
        restored_source_pdfs += 1
    qdrant_result: dict[str, Any] | None = None
    snap = manifest.get("qdrant_snapshot")
    if include_qdrant and snap:
        snap_path = backup / snap["file"]
        if not snap_path.is_file():
            raise FileNotFoundError(f"备份缺少 Qdrant 快照: {snap_path}")
        target_collection = collection or snap.get("collection") or "docqa_chunks"
        qdrant_result = restore_qdrant_snapshot(
            qdrant_url, target_collection, snap_path, recreate=recreate_qdrant
        )
    return {
        "backup": str(backup),
        "data_dir": str(data),
        "sqlite_files": restored_sqlite,
        "uploads": restored_uploads,
        "source_pdfs": restored_source_pdfs,
        "qdrant": qdrant_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="恢复 backup.py 生成的 data/ 与 Qdrant 快照")
    parser.add_argument("backup_dir")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--recreate-qdrant", action="store_true", help="上传前删除同名 Qdrant 集合")
    parser.add_argument("--clean-uploads", action="store_true", help="恢复前清空 data/uploads")
    parser.add_argument("--sqlite-dir", default=None, help="SQLite 恢复目标目录（默认与 --data-dir 相同）")
    args = parser.parse_args()
    print("提示：恢复前请先停止 docqa 应用容器（Qdrant 保持运行）。", flush=True)
    result = restore_data(
        args.backup_dir,
        data_dir=args.data_dir,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        include_qdrant=not args.skip_qdrant,
        recreate_qdrant=args.recreate_qdrant,
        clean_uploads=args.clean_uploads,
        sqlite_dir=args.sqlite_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
