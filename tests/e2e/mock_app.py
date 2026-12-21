"""E2E 专用服务端：复用真实 FastAPI 应用，仅替换模型/检索/LLM 为确定性桩。

默认使用内存存储，测试间互不影响；设置 E2E_SHARED_STORAGE=1 时改用
QDRANT_TEST_URL + DOCQA_REGISTRY 共享文件存储（用于多 worker / watcher / 备份恢复联调）。
"""

import os
import time
from pathlib import Path

import app as app_mod
from auth import UserStore
from conversation import ConversationStore
from store import DocumentStore
from tests.helpers import FakeEmbedModel, make_pdf_with_image

SEED_TEXT = "CT-001 手枪局 | Navi清A外-41\n原始笔记\n原站战术图 1 / 1"
SHARED_STORAGE = os.environ.get("E2E_SHARED_STORAGE") == "1"

_UPLOAD_DIR = Path("data/uploads")
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
(_UPLOAD_DIR / "anubis.pdf").write_bytes(make_pdf_with_image("CT-001 seed", size=(320, 180), two_images=True))


class FakeRetriever:
    def __init__(self) -> None:
        if SHARED_STORAGE:
            self.store = DocumentStore(
                url=os.environ.get("QDRANT_TEST_URL", "http://127.0.0.1:6333"),
                collection=os.environ.get("E2E_COLLECTION", "e2e_mw_chunks"),
                registry_path=os.environ.get("DOCQA_REGISTRY", "data/registry.sqlite"),
            )
        else:
            self.store = DocumentStore(url=":memory:", collection="e2e_chunks", registry_path=":memory:")
        self.model = FakeEmbedModel()
        self.chunks: list[dict] = []
        self._seed()
        self.refresh()

    def _seed(self) -> None:
        if SHARED_STORAGE and self.store.get_document("anubis") is not None:
            return
        doc = {
            "id": "anubis",
            "filename": "anubis-demo.pdf",
            "sha256": "seed-sha",
            "pages": 1,
            "chunks": 1,
            "created_at": "2026-12-18T00:00:00+00:00",
        }
        chunk = {"page": 1, "text": SEED_TEXT, "kind": "detail", "codes": ["CT-001"]}
        self.store.upsert_document(doc, [chunk], self.model.encode([SEED_TEXT]))

    def refresh(self) -> None:
        self.chunks = self.store.scroll_chunks()

    def search(self, question: str, doc_id: str | None = None, owner_id: str | None = None) -> list[dict]:
        chunks = self.store.scroll_chunks(doc_id) or self.store.scroll_chunks()
        if not chunks:
            return []
        c = chunks[0]
        text = c["text"]
        excerpt = text[:180]
        return [
            {
                "page": c["page"],
                "pages": [1, 2],
                "entry_code": "CT-001",
                "entry_title": "CT-001 demo",
                "text": text,
                "score": 0.016393,
                "vector_score": 1.0,
                "fusion_score": 0.016393,
                "rerank_score": None,
                "doc_id": c["doc_id"],
                "filename": c["filename"],
                "excerpt": excerpt,
                "excerpt_start": 0,
                "excerpt_end": len(excerpt),
            }
        ]

    def close(self) -> None:
        self.store.close()


def fake_chat(prompt: str) -> str:
    latency_ms = float(os.environ.get("E2E_ASK_LATENCY_MS", "0") or 0)
    if latency_ms > 0:
        time.sleep(latency_ms / 1000.0)
    return "这是示例回答：**Navi清A外-41**。[anubis-demo.pdf 第1页]"


def fake_chat_stream(prompt: str):
    if "慢速" in prompt:
        for part in ["慢速", "生成", "测试", "片段", "一", "二", "三", "四", "五", "六"]:
            time.sleep(0.35)
            yield part
        return
    if "多页测试" in prompt:
        time.sleep(0.05)
        yield "多页条目回答 [anubis-demo.pdf 第1-2页]"
        return
    for part in [
        "示例回答：",
        "**Navi清A外-41**",
        "。\n\n- 要点一\n- 要点二\n\n| 项目 | 值 |\n| --- | --- |\n| 来源 | 演示 |\n\n[anubis-demo.pdf 第1页]",
    ]:
        time.sleep(0.05)
        yield part


def fake_rewrite(question: str, history: list[dict]) -> str:
    if "它属于哪一方" in question:
        return "CT-001 属于哪一方？"
    return question


app_mod.Retriever = FakeRetriever
if not SHARED_STORAGE:
    app_mod.ConversationStore = lambda: ConversationStore(":memory:")
    app_mod.UserStore = lambda: UserStore(":memory:")
    app_mod.settings.upload_watch_interval = 0
    app_mod.settings.metrics_db = ":memory:"
elif os.environ.get("E2E_WATCH_INTERVAL"):
    app_mod.settings.upload_watch_interval = float(os.environ["E2E_WATCH_INTERVAL"])
app_mod.chat = fake_chat
app_mod.chat_stream = fake_chat_stream
app_mod.rewrite_question = fake_rewrite

app = app_mod.app
