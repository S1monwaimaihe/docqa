import hashlib
import io
import re
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

from store import DocumentStore, DuplicateDocumentError

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
ID_RE = re.compile(r"(?:CT|T)-\d{3}")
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


def parse_pdf(data: bytes) -> list[dict]:
    reader = PdfReader(io.BytesIO(data))
    chunks: list[dict] = []
    for page_no, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(
                {
                    "page": page_no,
                    "text": text,
                    "kind": classify_page(text),
                    "codes": extract_codes(text),
                }
            )
    if not chunks:
        raise ValueError("PDF 中没有可提取的文本")
    return chunks


def ingest_pdf(
    data: bytes,
    filename: str,
    doc_id: str,
    store: DocumentStore,
    model,
    save_file: bool = True,
    replace: bool = False,
) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    existing_sha = store.find_by_sha(sha)
    if existing_sha and existing_sha["id"] != doc_id:
        raise DuplicateDocumentError(existing_sha["id"])
    existing_doc = store.get_document(doc_id)
    if existing_doc and not replace:
        raise DuplicateDocumentError(doc_id)
    if existing_sha and existing_sha["id"] == doc_id and not replace:
        raise DuplicateDocumentError(doc_id)

    chunks = parse_pdf(data)
    vectors = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    doc = {
        "id": doc_id,
        "filename": filename,
        "sha256": sha,
        "pages": len({c["page"] for c in chunks}),
        "chunks": len(chunks),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    saved = store.upsert_document(doc, chunks, vectors)
    if save_file:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (UPLOAD_DIR / f"{doc_id}.pdf").write_bytes(data)
    return saved or {k: doc[k] for k in ("id", "filename", "pages", "chunks", "created_at")}
