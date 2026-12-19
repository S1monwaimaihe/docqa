import argparse
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer

from auth import UserStore
from constants import EMBED_MODEL
from entries import ENTRY_SCHEMA_VERSION, group_entries
from images import backfill_source_paths
from ingest import ingest_pdf
from store import DocumentStore

DEFAULT_PDF = Path("data/anubis-CT&T-20261216.pdf")
DEFAULT_DOC_ID = "anubis"


def load_model() -> SentenceTransformer:
    cached = isinstance(try_to_load_from_cache(EMBED_MODEL, "config.json"), str)
    return SentenceTransformer(EMBED_MODEL, local_files_only=cached)


def rebuild_entries(store: DocumentStore) -> None:
    docs = store.list_documents()
    if not docs:
        print("没有已登记的文档，无需重建条目块")
        return
    model = load_model()
    for doc in docs:
        chunks = store.scroll_chunks(doc["id"])
        entries = group_entries(chunks)
        if not entries:
            store.delete_entries(doc["id"])
            print(f"doc_id={doc['id']} 无可分组条目（无 CT/T 编号），已清理旧条目块")
            continue
        vectors = model.encode(
            [e["text"] for e in entries],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        count = store.upsert_entries(doc, entries, vectors)
        pages = sum(len(e["pages"]) for e in entries)
        print(f"doc_id={doc['id']} 条目块={count}（覆盖页数={pages}，页块总数={len(chunks)}）")
    store.set_index_meta("entry_schema_version", str(ENTRY_SCHEMA_VERSION))
    synced = backfill_source_paths(store)
    print(f"entry_schema_version={ENTRY_SCHEMA_VERSION}，回填 source_path={synced} 个文档")


def main() -> None:
    parser = argparse.ArgumentParser(description="将 PDF 解析、向量化并写入 Qdrant / 重建条目级父块")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF), help="PDF 文件路径")
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID, help="文档 ID（默认 anubis）")
    parser.add_argument("--owner", default="legacy", help="归属用户 ID/用户名（默认 legacy，首个注册账号会接管）")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="先清空当前 Qdrant 集合、文档注册表与索引元数据（会话保留），再入库 --pdf",
    )
    parser.add_argument(
        "--rebuild-entries",
        action="store_true",
        help="为已有文档按编号合并多页 detail 块重建条目级父块（不重新入库 PDF）",
    )
    args = parser.parse_args()

    try:
        store = DocumentStore(verify_index=not args.recreate)
        if args.recreate:
            store.recreate_collection()
            print(f"已重建索引集合 {store.collection}（文档注册表与索引元数据已重置，会话保留）")
    except RuntimeError as exc:
        raise SystemExit(f"错误: {exc}") from exc

    if args.rebuild_entries:
        rebuild_entries(store)
        store.close()
        return

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"找不到 PDF: {pdf_path}")
    owner_id = args.owner
    if owner_id != "legacy":
        users = UserStore()
        try:
            user = users.get_user(owner_id) or users.get_by_username(owner_id)
        finally:
            users.close()
        if user is None:
            raise SystemExit(f"找不到归属用户: {args.owner}")
        owner_id = str(user["id"])
    data = pdf_path.read_bytes()
    model = load_model()
    doc = ingest_pdf(
        data,
        pdf_path.name,
        args.doc_id,
        store,
        model,
        save_file=False,
        replace=True,
        source_path=str(pdf_path),
        owner_id=owner_id,
    )
    print(
        f"已入库 doc_id={doc['id']} filename={doc['filename']} "
        f"pages={doc['pages']} chunks={doc['chunks']}"
    )
    store.close()


if __name__ == "__main__":
    main()
