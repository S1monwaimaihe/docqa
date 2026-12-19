import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from conversation import ConversationStore
from entries import entry_schema_current
from images import backfill_source_paths, get_image_file, page_images, remove_document_images
from ingest import UPLOAD_DIR, doc_id_from_bytes, ingest_pdf
from llm import LLMError, chat, chat_stream
from log import setup_logging
from metrics import metrics
from rag import Retriever, build_prompt
from rewrite import HISTORY_LIMIT, rewrite_question
from store import DuplicateDocumentError

setup_logging()
logger = logging.getLogger("docqa.app")

retriever: Retriever | None = None
conversations: ConversationStore | None = None
upload_lock = threading.Lock()
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, conversations
    retriever = Retriever()
    conversations = ConversationStore()
    store = getattr(retriever, "store", None)
    if store is not None:
        synced = backfill_source_paths(store)
        if synced:
            logger.info("已回填源 PDF 路径 %d 个文档", synced)
        entry_schema_current(store)
    try:
        yield
    finally:
        close_retriever = getattr(retriever, "close", None)
        if callable(close_retriever):
            try:
                close_retriever()
            except Exception:
                logger.exception("关闭检索存储失败")
        if conversations is not None:
            try:
                conversations.close()
            except Exception:
                logger.exception("关闭会话库失败")


app = FastAPI(title="docqa", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def request_context(request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed = time.perf_counter() - start
        metrics.record(request.method, request.url.path, 500, elapsed)
        logger.exception(
            "rid=%s %s %s 未处理异常 elapsed=%.3fs",
            rid, request.method, request.url.path, elapsed,
        )
        raise
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = rid
    path = request.url.path
    if path not in ("/health", "/metrics"):
        metrics.record(request.method, path, response.status_code, elapsed)
        logger.info(
            "rid=%s %s %s status=%d elapsed=%.3fs",
            rid, request.method, path, response.status_code, elapsed,
        )
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    doc_id: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=40)


class Source(BaseModel):
    page: int
    pages: list[int] = []
    entry_code: str = ""
    entry_title: str = ""
    score: float
    vector_score: float = 0.0
    fusion_score: float = 0.0
    rerank_score: float | None = None
    doc_id: str = ""
    filename: str = ""
    excerpt: str = ""
    excerpt_start: int = 0
    excerpt_end: int = 0


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    session_id: str | None = None
    rewritten_query: str | None = None


class DocumentOut(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: str


class DocumentList(BaseModel):
    documents: list[DocumentOut]


class PageOut(BaseModel):
    doc_id: str
    filename: str
    page: int
    text: str


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class SessionList(BaseModel):
    sessions: list[SessionOut]


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    rewritten_query: str | None = None
    doc_id: str | None = None
    sources: list[Source] = Field(default_factory=list)
    created_at: str


class SessionMessages(BaseModel):
    session: SessionOut
    messages: list[MessageOut]


class SessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=60)


def _source_dict(h: dict) -> dict:
    return {
        "page": h["page"],
        "pages": h.get("pages") or [h["page"]],
        "entry_code": h.get("entry_code", ""),
        "entry_title": h.get("entry_title", ""),
        "score": h["score"],
        "vector_score": h.get("vector_score", 0.0),
        "fusion_score": h.get("fusion_score", 0.0),
        "rerank_score": h.get("rerank_score"),
        "doc_id": h.get("doc_id", ""),
        "filename": h.get("filename", ""),
        "excerpt": h.get("excerpt", ""),
        "excerpt_start": int(h.get("excerpt_start", 0)),
        "excerpt_end": int(h.get("excerpt_end", 0)),
    }


def _require_retriever() -> Retriever:
    if retriever is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    return retriever


def _check_doc_exists(doc_id: str | None) -> None:
    if doc_id and retriever is not None and getattr(retriever, "store", None) is not None:
        if retriever.store.get_document(doc_id) is None:
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")


def _require_conversations() -> ConversationStore:
    if conversations is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    return conversations


def _session_history(session_id: str | None) -> list[dict]:
    if not session_id:
        return []
    conv = _require_conversations()
    if conv.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return conv.recent_history(session_id, max_messages=HISTORY_LIMIT)


def _chunk_counts(rt) -> tuple[int, int]:
    chunks = getattr(rt, "chunks", []) if rt is not None else []
    entries = sum(1 for c in chunks if c.get("kind") == "entry")
    return len(chunks) - entries, entries


@app.get("/health")
def health() -> dict:
    pages, entries = _chunk_counts(retriever)
    return {"status": "ok", "chunks": pages + entries, "page_chunks": pages, "entries": entries}


@app.get("/ready")
def ready() -> dict:
    """就绪检查：Qdrant 与 SQLite 均可用才返回 200。"""
    try:
        rt = _require_retriever()
        rt.store.ping()
        _require_conversations().ping()
    except Exception as exc:
        logger.warning("readyz 检查失败: %s", exc)
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "reason": "storage_unavailable"},
        ) from exc
    pages, entries = _chunk_counts(rt)
    return {"status": "ready", "chunks": pages + entries, "page_chunks": pages, "entries": entries}


@app.get("/metrics")
def get_metrics() -> PlainTextResponse:
    pages, entries = _chunk_counts(retriever)
    store = getattr(retriever, "store", None)
    docs = len(store.list_documents()) if store is not None else 0
    sessions = len(conversations.list_sessions()) if conversations is not None else 0
    return PlainTextResponse(
        metrics.render(
            chunks=pages,
            entries=entries,
            documents=docs,
            sessions=sessions,
            input_price_per_1m=settings.llm_price_input_per_1m,
            output_price_per_1m=settings.llm_price_output_per_1m,
        ),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/documents", response_model=DocumentList)
def list_documents() -> DocumentList:
    docs = retriever.store.list_documents() if retriever is not None else []
    return DocumentList(documents=[DocumentOut(**d) for d in docs])


@app.post("/documents", status_code=201, response_model=DocumentOut)
def upload_document(file: UploadFile = File(...)) -> DocumentOut:
    rt = _require_retriever()
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 文件")
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件内容为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件过大（上限 50MB）")
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(status_code=400, detail="不是有效的 PDF 文件")
    doc_id = doc_id_from_bytes(data)
    with upload_lock:
        try:
            doc = ingest_pdf(
                data,
                filename,
                doc_id,
                rt.store,
                rt.model,
                save_file=True,
                replace=False,
            )
        except DuplicateDocumentError as exc:
            raise HTTPException(status_code=409, detail=f"文档已存在: {exc.existing_id}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc
        rt.refresh()
    return DocumentOut(**doc)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> Response:
    rt = _require_retriever()
    with upload_lock:
        if not rt.store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        (UPLOAD_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
        remove_document_images(doc_id)
        rt.refresh()
    return Response(status_code=204)


@app.get("/documents/{doc_id}/pages/{page}/images")
def list_page_images(doc_id: str, page: int) -> dict:
    rt = _require_retriever()
    doc = rt.store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    entries = page_images(doc, page)
    return {
        "doc_id": doc_id,
        "page": page,
        "images": [
            {
                "index": e["index"],
                "width": e["width"],
                "height": e["height"],
                "url": f"/documents/{doc_id}/pages/{page}/images/{e['index']}",
                "thumb_url": f"/documents/{doc_id}/pages/{page}/images/{e['index']}?variant=thumb",
            }
            for e in entries
        ],
    }


@app.get("/documents/{doc_id}/pages/{page}/images/{index}")
def get_page_image(doc_id: str, page: int, index: int, variant: str = "full") -> FileResponse:
    if variant not in ("full", "thumb"):
        raise HTTPException(status_code=400, detail="variant 仅支持 full 或 thumb")
    rt = _require_retriever()
    doc = rt.store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    is_thumb = variant == "thumb"
    path = get_image_file(doc, page, index, thumb=is_thumb)
    if path is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(
        path,
        media_type="image/webp" if is_thumb else "image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/documents/{doc_id}/pages/{page}", response_model=PageOut)
def get_document_page(doc_id: str, page: int) -> PageOut:
    rt = _require_retriever()
    if rt.store.get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    data = rt.store.get_page(doc_id, page)
    if data is None:
        raise HTTPException(status_code=404, detail=f"页不存在: {doc_id} 第{page}页")
    return PageOut(**data)


@app.get("/sessions", response_model=SessionList)
def list_sessions() -> SessionList:
    conv = _require_conversations()
    return SessionList(sessions=[SessionOut(**s) for s in conv.list_sessions()])


@app.post("/sessions", status_code=201, response_model=SessionOut)
def create_session() -> SessionOut:
    conv = _require_conversations()
    return SessionOut(**conv.create_session())


@app.get("/sessions/{session_id}/messages", response_model=SessionMessages)
def get_session_messages(
    session_id: str,
    limit: int | None = Query(None, ge=1, le=1000),
    before_id: int | None = Query(None, ge=1),
) -> SessionMessages:
    conv = _require_conversations()
    session = conv.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    messages = [
        MessageOut(
            id=m["id"],
            role=m["role"],
            content=m["content"],
            rewritten_query=m["rewritten_query"],
            doc_id=m["doc_id"],
            sources=[Source(**s) for s in m["sources"]],
            created_at=m["created_at"],
        )
        for m in conv.list_messages(session_id, limit=limit, before_id=before_id)
    ]
    return SessionMessages(session=SessionOut(**session), messages=messages)


@app.patch("/sessions/{session_id}", response_model=SessionOut)
def rename_session(session_id: str, req: SessionRename) -> SessionOut:
    conv = _require_conversations()
    try:
        session = conv.rename_session(session_id, req.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if session is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return SessionOut(**session)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> Response:
    conv = _require_conversations()
    if not conv.delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return Response(status_code=204)


def _prepare_ask(req: AskRequest) -> tuple[str, list[dict]]:
    """两套问答接口共用：会话历史 → 查询改写 → 文档检索。"""
    rt = _require_retriever()
    _check_doc_exists(req.doc_id)
    history = _session_history(req.session_id)
    rewritten = rewrite_question(req.question, history) if history else req.question
    hits = rt.search(rewritten, doc_id=req.doc_id)
    return rewritten, hits


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    rewritten, hits = _prepare_ask(req)
    try:
        answer = chat(build_prompt(rewritten, hits))
    except LLMError as exc:
        metrics.record_llm(0, 0, ok=False)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    sources = [Source(**_source_dict(h)) for h in hits]
    if req.session_id:
        conv = _require_conversations()
        # 先校验会话仍存在（add_turn 内部也会检查，这里转成 404）
        try:
            conv.add_turn(
                req.session_id,
                req.question,
                answer,
                rewritten_query=rewritten,
                doc_id=req.doc_id,
                sources=[s.model_dump() for s in sources],
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"会话不存在: {req.session_id}") from exc
    return AskResponse(
        answer=answer,
        sources=sources,
        session_id=req.session_id,
        rewritten_query=rewritten if req.session_id else None,
    )


_STREAM_END = object()


def _next_chunk(stream):
    try:
        return next(stream)
    except StopIteration:
        return _STREAM_END


async def stream_answer_events(
    request: Request,
    req: AskRequest,
    rewritten: str,
    sources: list[Source],
    prompt: str,
):
    """SSE 生成器：逐块检查客户端是否断开；断开/取消后不落库。"""

    async def disconnected() -> bool:
        try:
            return await request.is_disconnected()
        except Exception:
            return False

    if req.session_id:
        meta = {"session_id": req.session_id, "question": req.question, "rewritten_query": rewritten}
        yield f"event: query\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n"
    yield f"event: sources\ndata: {json.dumps([s.model_dump() for s in sources], ensure_ascii=False)}\n\n"
    parts: list[str] = []
    stream = chat_stream(prompt)
    try:
        while True:
            if await disconnected():
                logger.info("客户端已断开，停止生成 session_id=%s", req.session_id)
                return
            delta = await anyio.to_thread.run_sync(_next_chunk, stream)
            if delta is _STREAM_END:
                break
            parts.append(delta)
            yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
    except LLMError as exc:
        metrics.record_llm(0, 0, ok=False)
        yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
        return
    except asyncio.CancelledError:
        logger.info("流式生成被取消 session_id=%s", req.session_id)
        raise
    except Exception:
        logger.exception("流式生成发生未预期异常 session_id=%s", req.session_id)
        yield f"event: error\ndata: {json.dumps({'detail': '生成回答时发生内部错误'}, ensure_ascii=False)}\n\n"
        return
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("关闭流式生成器失败", exc_info=True)
    if await disconnected():
        logger.info("客户端已断开，未保存会话 session_id=%s", req.session_id)
        return
    if req.session_id and conversations is not None:
        try:
            conversations.add_turn(
                req.session_id,
                req.question,
                "".join(parts),
                rewritten_query=rewritten,
                doc_id=req.doc_id,
                sources=[s.model_dump() for s in sources],
            )
        except Exception:
            logger.exception("保存会话消息失败 session_id=%s", req.session_id)
    yield "event: done\ndata: [DONE]\n\n"


@app.post("/ask/stream")
async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
    rewritten, hits = _prepare_ask(req)
    prompt = build_prompt(rewritten, hits)
    sources = [Source(**_source_dict(h)) for h in hits]

    return StreamingResponse(
        stream_answer_events(request, req, rewritten, sources, prompt),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
