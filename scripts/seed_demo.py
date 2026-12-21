"""初始化 Demo 账号并入库无版权风险的示例 PDF（幂等，可重复执行）。

用法（容器内）：
  uv run --no-sync python scripts/seed_demo.py --docs-dir /demo-docs \
      --username demo --password Starport2026
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auth import UserStore  # noqa: E402
from ingest import ingest_pdf  # noqa: E402
from store import DocumentStore  # noqa: E402


def seed_demo(
    docs_dir: Path | str,
    users: UserStore,
    store: DocumentStore,
    model,
    *,
    username: str = "demo",
    password: str = "Starport2026",
    email: str = "",
):
    """创建演示用户（若不存在）并入库 docs_dir 下所有 PDF；返回 (user, docs)。"""
    user = users.get_by_username(username)
    if user is None:
        user, _first = users.register(username, password, role="user", email=email)
    owner_id = str(user["id"])
    ingested: list[dict] = []
    for path in sorted(Path(docs_dir).glob("*.pdf")):
        data = path.read_bytes()
        if not data:
            continue
        sha = hashlib.sha256(data).hexdigest()
        existing = store.find_by_sha(sha, owner_id)
        if existing is not None:
            ingested.append(existing)
            continue
        base_id = hashlib.sha256(data).hexdigest()[:10]
        doc_id = (
            store.available_doc_id(base_id, owner_id)
            if hasattr(store, "available_doc_id")
            else base_id
        )
        doc = ingest_pdf(
            data,
            path.name,
            doc_id,
            store,
            model,
            save_file=True,
            replace=False,
            owner_id=owner_id,
        )
        ingested.append(doc)
    return user, ingested


def main() -> None:
    parser = argparse.ArgumentParser(description="初始化 Demo 账号与示例文档")
    parser.add_argument("--docs-dir", default="deploy/demo/docs")
    parser.add_argument("--username", default=os.environ.get("DEMO_USERNAME", "demo"))
    parser.add_argument("--password", default=os.environ.get("DEMO_PASSWORD", "Starport2026"))
    parser.add_argument("--email", default=os.environ.get("DEMO_EMAIL", ""))
    args = parser.parse_args()

    from build_index import load_model

    store = DocumentStore()
    users = UserStore()
    try:
        model = load_model()
        user, docs = seed_demo(
            args.docs_dir,
            users,
            store,
            model,
            username=args.username,
            password=args.password,
            email=args.email,
        )
        print(f"demo user ready: {user['username']} ({user['id']})")
        for doc in docs:
            print(f"  - {doc['id']} {doc['filename']} pages={doc['pages']} chunks={doc['chunks']}")
    finally:
        store.close()
        users.close()


if __name__ == "__main__":
    main()
