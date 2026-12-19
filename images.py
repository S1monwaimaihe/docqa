import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader

from metrics import metrics

logger = logging.getLogger("docqa.images")

UPLOAD_DIR = Path("data/uploads")
IMAGE_CACHE_DIR = Path("data/images")
MAX_IMAGES_PER_PAGE = 6
MIN_IMAGE_SIDE = 64
THUMB_WIDTH = 360
THUMB_QUALITY = 75
CACHE_VERSION = 3
TRIM_MAX_FRAC = 0.12
TRIM_TOL = 10
_lock = threading.RLock()


def _legacy_source_pdf(doc: dict) -> Path | None:
    doc_id = str(doc.get("id") or "")
    candidates: list[Path] = []
    if doc_id:
        candidates.append(UPLOAD_DIR / f"{doc_id}.pdf")
    filename = Path(doc.get("filename") or "").name
    if filename:
        # 手工放入上传目录的原始文件（保留原始文件名）也应可作为源 PDF
        if doc_id:
            candidates.append(UPLOAD_DIR / filename)
        candidates.append(Path("data") / filename)
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def resolve_source_pdf(doc: dict) -> Path | None:
    """定位文档原始 PDF：优先 documents.source_path，其次兼容旧约定路径。"""
    recorded = doc.get("source_path")
    if recorded:
        try:
            path = Path(str(recorded))
            if path.is_file():
                return path
        except OSError:
            pass
    return _legacy_source_pdf(doc)


def backfill_source_paths(store) -> int:
    """为旧文档回填 documents.source_path（仅当目标 PDF 实际存在）。"""
    updated = 0
    for doc in store.list_documents():
        current = doc.get("source_path")
        if current and Path(str(current)).is_file():
            normalized = Path(str(current)).as_posix() if not Path(str(current)).is_absolute() else str(current)
            if normalized != current:
                store.set_source_path(doc["id"], normalized)
                updated += 1
            continue
        pdf = _legacy_source_pdf(doc)
        if pdf is not None:
            store.set_source_path(doc["id"], pdf.as_posix())
            updated += 1
    return updated


def _fingerprint(path: Path) -> dict | None:
    try:
        st = path.stat()
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return None


def _cache_dir(doc_id: str, page: int) -> Path:
    return IMAGE_CACHE_DIR / doc_id / str(page)



def _crop_desktop_screenshot(im):
    """裁剪桌面浏览器截图的顶部浏览器栏、底部视频控制条与右侧系统任务栏（仅高置信度匹配时生效）。"""
    width, height = im.size
    if width < 900 or not (1.2 <= width / max(height, 1) <= 2.05):
        return im
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    row_means = gray.mean(axis=1)
    top = 0
    limit = int(height * 0.3)
    for y in range(max(1, int(height * 0.05)), limit):
        prior = row_means[max(0, y - 12) : max(1, y - 2)]
        after = row_means[y : min(height, y + 8)]
        if len(prior) and len(after) and float(prior.mean()) > 150 and float(row_means[y]) < 100 and float(after.mean()) < 100:
            top = y
            break
    if top == 0:
        return im
    body_bottom = int(height * 0.9)
    if body_bottom - top < height * 0.5:
        return im
    col_means = gray[top:body_bottom, :].mean(axis=0)
    right = width
    for x in range(int(width * 0.85), int(width * 0.985)):
        if float(col_means[x]) <= 150:
            continue
        right_block = col_means[min(width - 1, x + 8) : min(width, x + 16)]
        if len(right_block) and float(right_block.mean()) < 140:
            right = x
            break
    box = (0, top, right, body_bottom)
    if box[2] - box[0] < width * 0.8:
        return im
    return im.crop(box)

def _trim_uniform_border(im):
    """保守裁掉四周纯色/近纯色边框（最多各裁 12%），整图纯色或裁剪过度时保持原图。"""
    arr = np.asarray(im, dtype=np.int16)
    height, width = arr.shape[0], arr.shape[1]
    max_y = int(height * TRIM_MAX_FRAC)
    max_x = int(width * TRIM_MAX_FRAC)

    def is_uniform(line, ref) -> bool:
        return bool(np.max(np.abs(line - ref)) <= TRIM_TOL)

    top = 0
    ref = arr[0, 0]
    while top < max_y and is_uniform(arr[top], ref):
        top += 1
    bottom = 0
    ref = arr[height - 1, 0]
    while bottom < max_y and is_uniform(arr[height - 1 - bottom], ref):
        bottom += 1
    left = 0
    ref = arr[0, 0]
    while left < max_x and is_uniform(arr[:, left], ref):
        left += 1
    right = 0
    ref = arr[0, width - 1]
    while right < max_x and is_uniform(arr[:, width - 1 - right], ref):
        right += 1
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return im
    box = (left, top, width - right, height - bottom)
    if box[2] - box[0] < max(64, width // 2) or box[3] - box[1] < max(64, height // 2):
        return im
    return im.crop(box)


def _cached_entries(
    cdir: Path, manifest: Path, pdf: Path | None, fingerprint: dict | None
) -> list[dict] | None:
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("读取图片缓存清单失败: %s", manifest, exc_info=True)
        return None
    if data.get("version") != CACHE_VERSION:
        return None
    if pdf is not None and data.get("fingerprint") != fingerprint:
        return None
    entries = data.get("images", [])
    for entry in entries:
        if not (cdir / entry.get("file", "")).is_file() or not (cdir / entry.get("thumb", "")).is_file():
            return None
    return entries


def page_images(doc: dict, page: int) -> list[dict]:
    """提取/读取某页内嵌图片（去纯色边框、按面积降序、去小图标、最多 6 张），生成全图 JPEG 与缩略 WebP。"""
    if page < 1:
        return []
    doc_id = str(doc.get("id") or "")
    if not doc_id:
        return []
    cdir = _cache_dir(doc_id, page)
    manifest = cdir / "manifest.json"
    pdf = resolve_source_pdf(doc)
    fingerprint = _fingerprint(pdf) if pdf is not None else None

    with _lock:
        cached = _cached_entries(cdir, manifest, pdf, fingerprint)
        if cached is not None:
            return cached
        if pdf is None:
            return []
        try:
            reader = PdfReader(str(pdf))
            if page > len(reader.pages):
                return []
            found: list[Any] = []
            for img_file in reader.pages[page - 1].images:
                try:
                    im = img_file.image
                    if im is None:
                        continue
                    width, height = im.size
                    if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
                        continue
                    rgb = im.convert("RGB")
                    if rgb is None:
                        continue
                    found.append((width * height, rgb))
                except Exception as exc:
                    logger.warning("读取内嵌图片失败 doc_id=%s page=%s: %s", doc_id, page, exc)
            found.sort(key=lambda x: -x[0])
            found = found[:MAX_IMAGES_PER_PAGE]
            cdir.mkdir(parents=True, exist_ok=True)
            entries: list[dict] = []
            for idx, (_, original) in enumerate(found):
                im = _trim_uniform_border(_crop_desktop_screenshot(original))
                width, height = im.size
                fname = f"{idx}.jpg"
                # 跨 worker/副本共享缓存目录：先写临时文件再原子替换，避免读到半写文件
                tmp_full = cdir / f".{fname}.{os.getpid()}.tmp"
                im.save(tmp_full, format="JPEG", quality=85, optimize=True)
                os.replace(tmp_full, cdir / fname)
                thumb_name = f"{idx}_thumb.webp"
                thumb_w = min(THUMB_WIDTH, width)
                thumb_h = max(1, round(height * thumb_w / width))
                thumb = im.resize((thumb_w, thumb_h))
                tmp_thumb = cdir / f".{thumb_name}.{os.getpid()}.tmp"
                thumb.save(tmp_thumb, format="WEBP", quality=THUMB_QUALITY, method=4)
                os.replace(tmp_thumb, cdir / thumb_name)
                if thumb is not im:
                    thumb.close()
                im.close()
                entries.append(
                    {
                        "index": idx,
                        "file": fname,
                        "thumb": thumb_name,
                        "width": width,
                        "height": height,
                    }
                )
            tmp_manifest = cdir / f".manifest.{os.getpid()}.tmp"
            tmp_manifest.write_text(
                json.dumps(
                    {"version": CACHE_VERSION, "fingerprint": fingerprint, "images": entries},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_manifest, manifest)
            return entries
        except Exception:
            metrics.record_image_failure("extract")
            logger.warning("提取页面图片失败 doc_id=%s page=%s", doc_id, page, exc_info=True)
            return []


def get_image_file(doc: dict, page: int, index: int, thumb: bool = False) -> Path | None:
    for entry in page_images(doc, page):
        if entry.get("index") == index:
            key = "thumb" if thumb else "file"
            path = _cache_dir(str(doc.get("id") or ""), page) / entry.get(key, "")
            return path if path.is_file() else None
    return None


def remove_document_images(doc_id: str) -> None:
    shutil.rmtree(IMAGE_CACHE_DIR / doc_id, ignore_errors=True)


def prune_image_cache(
    max_mb: float | None = None,
    max_age_days: float | None = None,
    dry_run: bool = False,
) -> dict:
    """按页目录（doc/page）LRU 清理 data/images 缓存：可同时按容量上限与最大未访问天数淘汰。"""
    root = IMAGE_CACHE_DIR
    if not root.is_dir():
        return {"removed_pages": 0, "freed_bytes": 0, "kept_pages": 0, "remaining_bytes": 0, "dry_run": dry_run}
    page_dirs: list[dict] = []
    for doc_dir in root.iterdir():
        if not doc_dir.is_dir():
            continue
        for page_dir in doc_dir.iterdir():
            if not page_dir.is_dir():
                continue
            files = [f for f in page_dir.rglob("*") if f.is_file()]
            if not files:
                continue
            size = sum(f.stat().st_size for f in files)
            latest = max(f.stat().st_mtime for f in files)
            page_dirs.append({"path": page_dir, "size": size, "latest": latest})
    page_dirs.sort(key=lambda x: x["latest"])  # 最久未访问优先淘汰
    total = sum(x["size"] for x in page_dirs)
    removed_pages = 0
    freed_bytes = 0
    kept: list[dict] = []

    def remove(entry: dict) -> None:
        nonlocal removed_pages, freed_bytes, total
        if not dry_run:
            shutil.rmtree(entry["path"], ignore_errors=True)
        removed_pages += 1
        freed_bytes += entry["size"]
        total -= entry["size"]

    now = time.time()
    for entry in page_dirs:
        if max_age_days is not None and entry["latest"] < now - max_age_days * 86400:
            remove(entry)
        else:
            kept.append(entry)
    if max_mb is not None:
        limit = max(0.0, max_mb) * 1024 * 1024
        remaining: list[dict] = []
        for entry in kept:  # 已经按 latest 升序
            if total > limit:
                remove(entry)
            else:
                remaining.append(entry)
        kept = remaining
    if not dry_run:
        for doc_dir in root.iterdir():
            if doc_dir.is_dir() and not any(doc_dir.iterdir()):
                doc_dir.rmdir()
    return {
        "removed_pages": removed_pages,
        "freed_bytes": freed_bytes,
        "kept_pages": len(kept),
        "remaining_bytes": max(0, total),
        "dry_run": dry_run,
    }
