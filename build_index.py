import argparse
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer

from ingest import EMBED_MODEL, classify_page, ingest_pdf
from store import DocumentStore

DEFAULT_PDF = Path("data/anubis-CT&T-20261216.pdf")
DEFAULT_DOC_ID = "anubis"


def main() -> None:
    parser = argparse.ArgumentParser(description="将 PDF 解析、向量化并写入 Qdrant")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF), help="PDF 文件路径")
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID, help="文档 ID（默认 anubis）")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"找不到 PDF: {pdf_path}")
    data = pdf_path.read_bytes()
    store = DocumentStore()
    cached = isinstance(try_to_load_from_cache(EMBED_MODEL, "config.json"), str)
    model = SentenceTransformer(EMBED_MODEL, local_files_only=cached)
    doc = ingest_pdf(data, pdf_path.name, args.doc_id, store, model, save_file=False, replace=True)
    print(
        f"已入库 doc_id={doc['id']} filename={doc['filename']} "
        f"pages={doc['pages']} chunks={doc['chunks']}"
    )


if __name__ == "__main__":
    main()
