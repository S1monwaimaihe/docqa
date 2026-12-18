import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader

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



def _crop_desktop_screenshot(im):
    """裁剪桌面浏览器截图的顶部浏览器栏、底部视频控制条与右侧系统任务栏（仅高置信度匹配时生效）。"""
    width, height = im.size
    if width < 1000 or not (1.55 <= width / max(height, 1) <= 2.0):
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
    for x in range(int(width * 0.9), int(width * 0.985)):
        left_ref = col_means[max(0, x - 4)]
        right_ref = col_means[min(width - 1, x + 4)]
        if col_means[x] > 80 and col_means[x] >= left_ref + 20 and col_means[x] >= right_ref + 20:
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
                im.save(cdir / fname, format="JPEG", quality=85, optimize=True)
                thumb_name = f"{idx}_thumb.webp"
                thumb_w = min(THUMB_WIDTH, width)
                thumb_h = max(1, round(height * thumb_w / width))
                thumb = im.resize((thumb_w, thumb_h))
                thumb.save(cdir / thumb_name, format="WEBP", quality=THUMB_QUALITY, method=4)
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
            manifest.write_text(
                json.dumps(
                    {"version": CACHE_VERSION, "fingerprint": fingerprint, "images": entries},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            return entries
        except Exception:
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
