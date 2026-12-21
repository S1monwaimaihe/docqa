import hashlib
import io
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

from config import settings
from constants import ID_RE
from entries import group_entries
from ocr import ocr_pil_image
from store import DocumentStore, DuplicateDocumentError

logger = logging.getLogger("docqa.ingest")
UPLOAD_DIR = Path("data/uploads")


def classify_page(text: str) -> str:
    """给页块打类型标签：cover 封面 / toc 目录 / section 分区扉页 / detail 正文页。"""
    if "CS2 TACTICAL LIBRARY" in text:
        return "cover"
    if text.lstrip().startswith("战术目录"):
        return "toc"
    if "个内容条目" in text and ("防守方" in text or "进攻方" in text):
        return "section"
    return "detail"


def extract_codes(text: str) -> list[str]:
    return sorted(set(ID_RE.findall(text.upper())))


def doc_id_from_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


def _extract_page_images(page, max_images: int = 1):
    """提取页内嵌图，按面积从大到小返回最多 max_images 张 PIL 图。"""
    found = []
    try:
        images = list(page.images)
    except Exception:
        return []
    for img_file in images:
        try:
            im = img_file.image
            if im is None:
                continue
            width, height = im.size
            if width < 64 or height < 64:
                im.close()
                continue
            found.append((width * height, im))
        except Exception:
            continue
    found.sort(key=lambda item: item[0], reverse=True)
    keep = found[: max(1, int(max_images))]
    for _, im in found[max(1, int(max_images)) :]:
        try:
            im.close()
        except Exception:
            pass
    return [im for _, im in keep]


def _ocr_page(page) -> str:
    """提取页内最大内嵌图并 OCR（用于无文字扫描页）。"""
    images = _extract_page_images(page, max_images=1)
    if not images:
        return ""
    best = images[0]
    try:
        return ocr_pil_image(best).strip()
    finally:
        try:
            best.close()
        except Exception:
            pass


def _ocr_embedded_images(page, existing_text: str, deadline: float | None, time_limit: float) -> str:
    """对正文页内嵌图做 OCR，返回去重后的附加文本（仅当配置开启时调用）。"""
    if not settings.ocr_embedded_images:
        return ""
    images = _extract_page_images(page, max_images=settings.ocr_max_images_per_page)
    extras: list[str] = []
    try:
        for im in images:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"PDF 解析超时（超过 {time_limit:g} 秒）")
            try:
                recognized = ocr_pil_image(im).strip()
            except Exception:
                logger.warning("内嵌图 OCR 失败", exc_info=True)
                recognized = ""
            if recognized and recognized not in existing_text and recognized not in extras:
                extras.append(recognized)
    finally:
        for im in images:
            try:
                im.close()
            except Exception:
                pass
    return "\n".join(extras)


def parse_pdf(
    data: bytes,
    *,
    max_pages: int | None = None,
    max_seconds: float | None = None,
) -> list[dict]:
    """解析 PDF 为页块；限制页数与解析总时长（超时在页间/OCR 后检查）。"""
    page_limit = settings.max_pdf_pages if max_pages is None else max_pages
    time_limit = settings.max_ingest_seconds if max_seconds is None else max_seconds
    reader = PdfReader(io.BytesIO(data))
    total_pages = len(reader.pages)
    if page_limit and page_limit > 0 and total_pages > page_limit:
        raise ValueError(f"PDF 页数 {total_pages} 超过上限 {page_limit}")
    deadline = time.monotonic() + time_limit if time_limit and time_limit > 0 else None
    chunks: list[dict] = []
    for page_no, page in enumerate(reader.pages, 1):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"PDF 解析超时（超过 {time_limit:g} 秒）")
        text = (page.extract_text() or "").strip()
        if not text:
            text = _ocr_page(page)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"PDF 解析超时（超过 {time_limit:g} 秒）")
            if text:
                logger.info("第%d页无文本，已通过 OCR 识别", page_no)
        if text:
            extra = _ocr_embedded_images(page, text, deadline, time_limit)
            if extra:
                text = text + "\n【图片OCR】" + extra
            chunks.append(
                {
                    "page": page_no,
                    "text": text,
                    "kind": classify_page(text),
                    "codes": extract_codes(text),
                }
            )
    if not chunks:
        raise ValueError("PDF 中没有可提取的文本（扫描版需 OCR 识别出内容）")
    return chunks


def record_source_path(path: Path | str) -> str:
    """记录源 PDF 路径：项目内路径存 POSIX 相对路径（兼容 Windows 主机与 Linux 容器），项目外保留绝对路径。"""
    p = Path(path)
    try:
        if p.is_absolute():
            return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        return p.as_posix()
    except ValueError:
        return str(p)


def ingest_pdf(
    data: bytes,
    filename: str,
    doc_id: str,
    store: DocumentStore,
    model,
    save_file: bool = True,
    replace: bool = False,
    source_path: str | None = None,
    owner_id: str = "legacy",
) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    existing_sha = store.find_by_sha(sha, owner_id)
    if existing_sha and existing_sha["id"] != doc_id:
        raise DuplicateDocumentError(existing_sha["id"])
    existing_doc = store.get_document(doc_id)
    if existing_doc and existing_doc.get("owner_id", "legacy") != owner_id:
        raise DuplicateDocumentError(doc_id)
    if existing_doc and not replace:
        raise DuplicateDocumentError(doc_id)
    if existing_sha and existing_sha["id"] == doc_id and not replace:
        raise DuplicateDocumentError(doc_id)

    chunks = parse_pdf(data, max_pages=settings.max_pdf_pages, max_seconds=settings.max_ingest_seconds)
    vectors = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    upload_path = UPLOAD_DIR / f"{doc_id}.pdf"
    if save_file:
        recorded_source = record_source_path(upload_path)
    elif source_path:
        recorded_source = record_source_path(source_path)
    else:
        recorded_source = None
    doc = {
        "id": doc_id,
        "filename": filename,
        "sha256": sha,
        "pages": len({c["page"] for c in chunks}),
        "chunks": len(chunks),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_path": recorded_source,
        "owner_id": owner_id,
    }
    saved = store.upsert_document(doc, chunks, vectors)
    if save_file:
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(data)
    try:
        entries = group_entries(chunks)
        if entries:
            entry_vectors = model.encode(
                [e["text"] for e in entries],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            store.upsert_entries(doc, entries, entry_vectors)
        else:
            store.delete_entries(doc_id)
    except Exception:
        # 条目级父块失败时退回页级检索，避免影响上传成功
        logger.exception("条目录入失败，保留页级检索 doc_id=%s", doc_id)
        try:
            store.delete_entries(doc_id)
        except Exception:
            logger.exception("清理失败条目块出错 doc_id=%s", doc_id)
    return saved or {k: doc[k] for k in ("id", "filename", "pages", "chunks", "created_at")}
