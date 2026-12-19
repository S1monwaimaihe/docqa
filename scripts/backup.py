"""备份 data/（SQLite 注册表/会话、uploads 源 PDF）与 Qdrant 集合快照；不包含可重建的 data/images。"""

import argparse
import hashlib
import json
import shutil
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sqlite_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src), timeout=10)
    dst_conn = sqlite3.connect(str(dst), timeout=10)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def export_qdrant_snapshot(base_url: str, collection: str) -> tuple[str, bytes]:
    base = base_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/collections/{collection}/snapshots",
        data=b"{}",
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = payload.get("result", payload)
    name = result.get("name") if isinstance(result, dict) else None
    if not name:
        raise RuntimeError(f"Qdrant 未返回快照名: {payload!r}")
    with urllib.request.urlopen(f"{base}/collections/{collection}/snapshots/{name}", timeout=300) as resp:
        data = resp.read()
    try:  # 已下载到本地备份；清理 Qdrant 端临时快照，避免重复备份占满 Qdrant 存储
        delete_req = urllib.request.Request(
            f"{base}/collections/{collection}/snapshots/{name}", method="DELETE"
        )
        with urllib.request.urlopen(delete_req, timeout=30) as resp:
            resp.read()
    except Exception:
        pass
    return str(name), data


def backup_data(
    data_dir: Path | str,
    out_dir: Path | str,
    qdrant_url: str = "http://127.0.0.1:6333",
    collection: str = "docqa_chunks",
    include_qdrant: bool = True,
) -> dict[str, Any]:
    data = Path(data_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sqlite_files: list[dict[str, Any]] = []
    for src in sorted(data.glob("*.sqlite")):
        dst = out / src.name
        _sqlite_backup(src, dst)
        sqlite_files.append({"name": src.name, "size": dst.stat().st_size, "sha256": _sha256(dst)})
    uploads_src = data / "uploads"
    uploads_dst = out / "uploads"
    uploads: list[dict[str, Any]] = []
    if uploads_src.is_dir():
        uploads_dst.mkdir(parents=True, exist_ok=True)
        for src in sorted(p for p in uploads_src.iterdir() if p.is_file()):
            dst = uploads_dst / src.name
            shutil.copy2(src, dst)
            uploads.append({"name": src.name, "size": dst.stat().st_size, "sha256": _sha256(dst)})
    source_pdfs: list[dict[str, Any]] = []
    root_pdf_dst = out / "source_pdfs"
    for src in sorted(data.glob("*.pdf")):
        root_pdf_dst.mkdir(parents=True, exist_ok=True)
        dst = root_pdf_dst / src.name
        shutil.copy2(src, dst)
        source_pdfs.append({"name": src.name, "size": dst.stat().st_size, "sha256": _sha256(dst)})
    qdrant_snapshot: dict[str, Any] | None = None
    if include_qdrant:
        name, content = export_qdrant_snapshot(qdrant_url, collection)
        snap_path = out / "qdrant.snapshot"
        snap_path.write_bytes(content)
        qdrant_snapshot = {
            "name": name,
            "file": snap_path.name,
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "collection": collection,
        }
    manifest: dict[str, Any] = {
        "version": 1,
        "created_at": created_at,
        "sqlite_files": sqlite_files,
        "uploads": uploads,
        "source_pdfs": source_pdfs,
        "qdrant_snapshot": qdrant_snapshot,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="备份 data/ 与 Qdrant 快照（不含可重建的 data/images）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default=None, help="备份目录（默认 backups/docqa-<UTC时间>）")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default="docqa_chunks")
    parser.add_argument("--skip-qdrant", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else Path("backups") / f"docqa-{stamp}"
    manifest = backup_data(
        args.data_dir,
        out,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        include_qdrant=not args.skip_qdrant,
    )
    print(json.dumps({"out": str(out), "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
