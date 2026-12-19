"""清理 data/uploads 中与规范副本 {doc_id}.pdf 字节完全相同的重复 PDF。

默认仅报告（dry-run）；传入 --apply 才删除重复文件，或配合 --archive-dir 移动到备份目录。
规范副本判定优先选择文件名等于注册表 documents.id 的文件，其次保留注册表 filename 对应文件。
"""

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _registry_names(registry: Path) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    filenames: set[str] = set()
    if not registry.is_file():
        return ids, filenames
    conn = sqlite3.connect(str(registry))
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if not cols:
            return ids, filenames
        for row in conn.execute("SELECT id, filename FROM documents").fetchall():
            if row[0]:
                ids.add(str(row[0]))
            if row[1]:
                filenames.add(Path(str(row[1])).name)
    finally:
        conn.close()
    return ids, filenames


def dedupe_uploads(
    uploads_dir: Path | str = "data/uploads",
    registry: Path | str = "data/registry.sqlite",
    *,
    apply: bool = False,
    archive_dir: Path | str | None = None,
) -> dict[str, Any]:
    root = Path(uploads_dir)
    if not root.is_dir():
        return {"uploads_dir": str(root), "groups": 0, "duplicates": [], "kept": [], "freed_bytes": 0, "applied": False}
    doc_ids, filenames = _registry_names(Path(registry))
    by_hash: dict[str, list[Path]] = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() == ".pdf":
            by_hash.setdefault(_sha256(p), []).append(p)
    kept: list[str] = []
    duplicates: list[dict[str, Any]] = []
    groups = 0
    freed = 0
    archive = Path(archive_dir) if archive_dir else None
    for digest, files in sorted(by_hash.items()):
        if len(files) < 2:
            if files:
                kept.append(files[0].name)
            continue
        groups += 1
        def priority(p: Path) -> tuple[int, int, str]:
            canonical = p.stem in doc_ids
            named = p.name in filenames
            return (0 if canonical else 1, 0 if named else 1, p.name)

        ordered = sorted(files, key=priority)
        keep = ordered[0]
        kept.append(keep.name)
        for dup in ordered[1:]:
            size = dup.stat().st_size
            entry = {"name": dup.name, "kept": keep.name, "sha256": digest, "size": size}
            if apply:
                if archive is not None:
                    archive.mkdir(parents=True, exist_ok=True)
                    target = archive / dup.name
                    if target.exists():
                        entry["skipped"] = f"归档目标已存在: {target}"
                        duplicates.append(entry)
                        continue
                    shutil.move(str(dup), str(target))
                    entry["archived_to"] = str(target)
                else:
                    dup.unlink()
            duplicates.append(entry)
            freed += 0 if entry.get("skipped") else size
    return {
        "uploads_dir": str(root),
        "groups": groups,
        "kept": kept,
        "duplicates": duplicates,
        "freed_bytes": freed,
        "applied": bool(apply),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="去重 data/uploads 中与规范副本完全相同的 PDF")
    parser.add_argument("--uploads-dir", default="data/uploads")
    parser.add_argument("--registry", default="data/registry.sqlite")
    parser.add_argument("--apply", action="store_true", help="实际删除/移动重复文件（默认仅报告）")
    parser.add_argument("--archive-dir", default=None, help="配合 --apply 将重复文件移至该目录而不是删除")
    args = parser.parse_args()
    result = dedupe_uploads(
        args.uploads_dir,
        args.registry,
        apply=args.apply,
        archive_dir=args.archive_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
