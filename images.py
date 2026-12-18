import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Any

from pypdf import PdfReader

logger = logging.getLogger("docqa.images")

UPLOAD_DIR = Path("data/uploads")
IMAGE_CACHE_DIR = Path("data/images")
MAX_IMAGES_PER_PAGE = 6
MIN_IMAGE_SIDE = 64
_lock = threading.RLock()


def resolve_source_pdf(doc: dict) -> Path | None:
    """定位文档原始 PDF：上传文档在 data/uploads/{doc_id}.pdf，内置/文库文档在 data/{filename}。"""
    doc_id = str(doc.get("id") or "")
    candidates: list[Path] = []
    if doc_id:
        candidates.append(UPLOAD_DIR / f"{doc_id}.pdf")
    filename = Path(doc.get("filename") or "").name
    if filename:
        candidates.append(Path("data") / filename)
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def _fingerprint(path: Path) -> dict | None:
    try:
        st = path.stat()
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return None


def _cache_dir(doc_id: str, page: int) -> Path:
    return IMAGE_CACHE_DIR / doc_id / str(page)


def page_images(doc: dict, page: int) -> list[dict]:
    """提取/读取某页内嵌图片（按面积降序、去小图标、最多 6 张），返回缓存清单。"""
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
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                if pdf is None or data.get("fingerprint") == fingerprint:
                    return [
                        e
                        for e in data.get("images", [])
                        if (cdir / e.get("file", "")).is_file()
                    ]
            except Exception:
                logger.warning("读取图片缓存清单失败 doc_id=%s page=%s", doc_id, page, exc_info=True)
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
                    found.append((width * height, width, height, rgb))
                except Exception as exc:
                    logger.warning("读取内嵌图片失败 doc_id=%s page=%s: %s", doc_id, page, exc)
            found.sort(key=lambda x: -x[0])
            found = found[:MAX_IMAGES_PER_PAGE]
            cdir.mkdir(parents=True, exist_ok=True)
            entries: list[dict] = []
            for idx, (_, width, height, im) in enumerate(found):
                fname = f"{idx}.jpg"
                im.save(cdir / fname, format="JPEG", quality=85, optimize=True)
                im.close()
                entries.append({"index": idx, "file": fname, "width": width, "height": height})
            manifest.write_text(
                json.dumps({"fingerprint": fingerprint, "images": entries}, ensure_ascii=False),
                encoding="utf-8",
            )
            return entries
        except Exception:
            logger.warning("提取页面图片失败 doc_id=%s page=%s", doc_id, page, exc_info=True)
            return []


def get_image_file(doc: dict, page: int, index: int) -> Path | None:
    for entry in page_images(doc, page):
        if entry.get("index") == index:
            path = _cache_dir(str(doc.get("id") or ""), page) / entry.get("file", "")
            return path if path.is_file() else None
    return None


def remove_document_images(doc_id: str) -> None:
    shutil.rmtree(IMAGE_CACHE_DIR / doc_id, ignore_errors=True)
