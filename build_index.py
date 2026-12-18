import argparse
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer

from constants import EMBED_MODEL
from ingest import ingest_pdf
from store import DocumentStore

DEFAULT_PDF = Path("data/anubis-CT&T-20261216.pdf")
DEFAULT_DOC_ID = "anubis"


def main() -> None:
    parser = argparse.ArgumentParser(description="将 PDF 解析、向量化并写入 Qdrant")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF), help="PDF 文件路径")
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID, help="文档 ID（默认 anubis）")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="先清空当前 Qdrant 集合、文档注册表与索引元数据（会话保留），再入库 --pdf",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"找不到 PDF: {pdf_path}")
    data = pdf_path.read_bytes()
    try:
        store = DocumentStore(verify_index=not args.recreate)
        if args.recreate:
            store.recreate_collection()
            print(f"已重建索引集合 {store.collection}（文档注册表与索引元数据已重置，会话保留）")
    except RuntimeError as exc:
        raise SystemExit(f"错误: {exc}") from exc
    cached = isinstance(try_to_load_from_cache(EMBED_MODEL, "config.json"), str)
    model = SentenceTransformer(EMBED_MODEL, local_files_only=cached)
    doc = ingest_pdf(data, pdf_path.name, args.doc_id, store, model, save_file=False, replace=True)
    print(
        f"已入库 doc_id={doc['id']} filename={doc['filename']} "
        f"pages={doc['pages']} chunks={doc['chunks']}"
    )


if __name__ == "__main__":
    main()
