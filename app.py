import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import TOKEN_TTL_SECONDS, RateLimiter, UserStore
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
from watcher import UploadWatcher

setup_logging()
logger = logging.getLogger("docqa.app")

retriever: Retriever | None = None
conversations: ConversationStore | None = None
users: UserStore | None = None
upload_watcher: UploadWatcher | None = None
upload_lock = threading.Lock()
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
COOKIE_NAME = "docqa_token"
login_limiter = RateLimiter(20, 60)
register_limiter = RateLimiter(20, 60)


def _metrics_db_path() -> str:
    if settings.metrics_db:
        return settings.metrics_db
    registry = settings.docqa_registry
    if not registry or registry == ":memory:":
        return ""
    return str(Path(registry).parent / "metrics.sqlite")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, conversations, users, upload_watcher
    login_limiter.reset()
    register_limiter.reset()
    metrics.attach_shared(_metrics_db_path())
    retriever = Retriever()
    conversations = ConversationStore()
    users = UserStore()
    store = getattr(retriever, "store", None)
    if store is not None:
        synced = backfill_source_paths(store)
        if synced:
            logger.info("已回填源 PDF 路径 %d 个文档", synced)
        entry_schema_current(store)
    upload_watcher = UploadWatcher(retriever, users, ingest_lock=upload_lock)
    upload_watcher.start()
    try:
        yield
    finally:
        if upload_watcher is not None:
            try:
                upload_watcher.stop()
            except Exception:
                logger.exception("停止上传目录监听失败")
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
        if users is not None:
            try:
                users.close()
            except Exception:
                logger.exception("关闭用户库失败")
        metrics.close_shared()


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


class AuthRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: str
    username: str
    role: str
    created_at: str


class AuthResponse(BaseModel):
    token: str
    user: UserOut


class PasswordChangeRequest(BaseModel):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class AdminUserCreate(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    role: str = Field(default="user", pattern="^(admin|user)$")


class AdminRoleUpdate(BaseModel):
    role: str = Field(pattern="^(admin|user)$")


class AdminPasswordReset(BaseModel):
    new_password: str | None = Field(default=None, max_length=128)


class AdminUserList(BaseModel):
    users: list[UserOut]


class AdminPasswordResetOut(BaseModel):
    user: UserOut
    password: str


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


def _check_doc_exists(doc_id: str | None, owner_id: str | None = None) -> None:
    if doc_id and retriever is not None and getattr(retriever, "store", None) is not None:
        if retriever.store.get_document(doc_id, owner_id=owner_id) is None:
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")


def _require_conversations() -> ConversationStore:
    if conversations is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    return conversations


def _require_users() -> UserStore:
    if users is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    return users


def _client_ip(request: Request) -> str:
    return request.client.host if request.client is not None else "unknown"


def _request_token(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(COOKIE_NAME, "")


def _current_user(request: Request) -> dict:
    token = _request_token(request)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="需要登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = _require_users().verify_token(token)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="登录已失效，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.user_id = user["id"]
    return user


def _require_admin(user: dict = Depends(_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


def _auth_response(response: Response, user: dict) -> AuthResponse:
    token = _require_users().issue_token(user)
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=bool(settings.auth_cookie_secure),
        path="/",
    )
    return AuthResponse(token=token, user=UserOut(**user))


def _session_history(session_id: str | None, owner_id: str | None = None) -> list[dict]:
    if not session_id:
        return []
    conv = _require_conversations()
    if conv.get_session(session_id, owner_id) is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return conv.recent_history(session_id, max_messages=HISTORY_LIMIT)


def _chunk_counts(rt) -> tuple[int, int]:
    sync = getattr(rt, "refresh_if_stale", None) if rt is not None else None
    if callable(sync):
        try:
            sync()
        except Exception:
            logger.debug("刷新跨 worker 索引缓存失败", exc_info=True)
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


@app.post("/auth/register", status_code=201, response_model=AuthResponse)
def auth_register(req: AuthRequest, request: Request, response: Response) -> AuthResponse:
    if not register_limiter.allow(f"register:{_client_ip(request)}"):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    store = _require_users()
    if not settings.allow_registration and store.count_users() > 0:
        raise HTTPException(status_code=403, detail="当前已关闭新用户注册")
    try:
        user, first = store.register(req.username, req.password)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=409 if "已存在" in message else 400, detail=message) from exc
    if first:
        rt = retriever
        doc_store = getattr(rt, "store", None) if rt is not None else None
        if doc_store is not None and hasattr(doc_store, "claim_legacy_docs"):
            claimed = doc_store.claim_legacy_docs(user["id"])
            if claimed and rt is not None:
                rt.refresh()
            logger.info("首个账号 %s 接管无主文档 %d 个", user["username"], claimed)
        if conversations is not None:
            conversations.claim_legacy_sessions(user["id"])
    return _auth_response(response, user)


@app.post("/auth/login", response_model=AuthResponse)
def auth_login(req: AuthRequest, request: Request, response: Response) -> AuthResponse:
    if not login_limiter.allow(f"login:{_client_ip(request)}"):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    store = _require_users()
    remaining = store.login_lock_remaining(req.username)
    if remaining > 0:
        raise HTTPException(
            status_code=429,
            detail=f"登录失败次数过多，请 {remaining} 秒后再试",
            headers={"Retry-After": str(remaining)},
        )
    user = store.authenticate(req.username, req.password)
    if user is None:
        remaining = store.login_lock_remaining(req.username)
        if remaining > 0:
            raise HTTPException(
                status_code=429,
                detail=f"登录失败次数过多，请 {remaining} 秒后再试",
                headers={"Retry-After": str(remaining)},
            )
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    return _auth_response(response, user)


@app.post("/auth/logout")
def auth_logout(request: Request, response: Response) -> dict:
    token = _request_token(request)
    if token and users is not None:
        user = users.verify_token(token)
        if user is not None:
            users.revoke_tokens(user["id"])
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/auth/me", response_model=UserOut)
def auth_me(user: dict = Depends(_current_user)) -> UserOut:
    return UserOut(**user)


@app.post("/auth/password", response_model=AuthResponse)
def auth_change_password(
    req: PasswordChangeRequest,
    response: Response,
    user: dict = Depends(_current_user),
) -> AuthResponse:
    try:
        updated = _require_users().change_password(user["id"], req.old_password, req.new_password)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=message) from exc
    return _auth_response(response, updated)


@app.get("/admin/users", response_model=AdminUserList)
def admin_list_users(admin: dict = Depends(_require_admin)) -> AdminUserList:
    del admin
    return AdminUserList(users=[UserOut(**u) for u in _require_users().list_users()])


@app.post("/admin/users", status_code=201, response_model=UserOut)
def admin_create_user(req: AdminUserCreate, admin: dict = Depends(_require_admin)) -> UserOut:
    del admin
    try:
        user, _ = _require_users().register(req.username, req.password, role=req.role)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=409 if "已存在" in message else 400, detail=message) from exc
    return UserOut(**user)


@app.patch("/admin/users/{user_id}/role", response_model=UserOut)
def admin_update_role(
    user_id: str,
    req: AdminRoleUpdate,
    admin: dict = Depends(_require_admin),
) -> UserOut:
    del admin
    try:
        updated = _require_users().set_role(user_id, req.role)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "不存在" in message else 400, detail=message) from exc
    return UserOut(**updated)


@app.post("/admin/users/{user_id}/reset-password", response_model=AdminPasswordResetOut)
def admin_reset_password(
    user_id: str,
    req: AdminPasswordReset,
    admin: dict = Depends(_require_admin),
) -> AdminPasswordResetOut:
    del admin
    try:
        updated, password = _require_users().reset_password(user_id, req.new_password)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "用户不存在" in message else 400, detail=message) from exc
    return AdminPasswordResetOut(user=UserOut(**updated), password=password)


@app.delete("/admin/users/{user_id}", status_code=204)
def admin_delete_user(user_id: str, admin: dict = Depends(_require_admin)) -> Response:
    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="不能删除当前登录账号")
    store = _require_users()
    try:
        store.delete_user(user_id)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "不存在" in message else 400, detail=message) from exc
    rt = retriever
    if rt is not None and getattr(rt, "store", None) is not None:
        with upload_lock:
            docs = rt.store.list_documents(owner_id=user_id)
            for doc in docs:
                rt.store.delete_document(doc["id"], user_id)
                (UPLOAD_DIR / f"{doc['id']}.pdf").unlink(missing_ok=True)
                remove_document_images(doc["id"])
            if docs:
                rt.refresh()
    if conversations is not None:
        for sess in conversations.list_sessions(owner_id=user_id):
            conversations.delete_session(sess["id"], user_id)
    return Response(status_code=204)


@app.get("/documents", response_model=DocumentList)
def list_documents(user: dict = Depends(_current_user)) -> DocumentList:
    docs = retriever.store.list_documents(owner_id=user["id"]) if retriever is not None else []
    return DocumentList(documents=[DocumentOut(**d) for d in docs])


@app.post("/documents", status_code=201, response_model=DocumentOut)
def upload_document(file: UploadFile = File(...), user: dict = Depends(_current_user)) -> DocumentOut:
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
    owner_id = user["id"]
    base_id = doc_id_from_bytes(data)
    doc_id = (
        rt.store.available_doc_id(base_id, owner_id)
        if hasattr(rt.store, "available_doc_id")
        else base_id
    )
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
                owner_id=owner_id,
            )
        except DuplicateDocumentError as exc:
            raise HTTPException(status_code=409, detail=f"文档已存在: {exc.existing_id}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc
        rt.refresh()
    return DocumentOut(**doc)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, user: dict = Depends(_current_user)) -> Response:
    rt = _require_retriever()
    with upload_lock:
        if not rt.store.delete_document(doc_id, user["id"]):
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        (UPLOAD_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
        remove_document_images(doc_id)
        rt.refresh()
    return Response(status_code=204)


@app.get("/documents/{doc_id}/pages/{page}/images")
def list_page_images(doc_id: str, page: int, user: dict = Depends(_current_user)) -> dict:
    rt = _require_retriever()
    doc = rt.store.get_document(doc_id, user["id"])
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
def get_page_image(
    doc_id: str, page: int, index: int, variant: str = "full", user: dict = Depends(_current_user)
) -> FileResponse:
    if variant not in ("full", "thumb"):
        raise HTTPException(status_code=400, detail="variant 仅支持 full 或 thumb")
    rt = _require_retriever()
    doc = rt.store.get_document(doc_id, user["id"])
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
def get_document_page(doc_id: str, page: int, user: dict = Depends(_current_user)) -> PageOut:
    rt = _require_retriever()
    if rt.store.get_document(doc_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    data = rt.store.get_page(doc_id, page)
    if data is None:
        raise HTTPException(status_code=404, detail=f"页不存在: {doc_id} 第{page}页")
    return PageOut(**data)


@app.get("/sessions", response_model=SessionList)
def list_sessions(user: dict = Depends(_current_user)) -> SessionList:
    conv = _require_conversations()
    return SessionList(sessions=[SessionOut(**s) for s in conv.list_sessions(user["id"])])


@app.post("/sessions", status_code=201, response_model=SessionOut)
def create_session(user: dict = Depends(_current_user)) -> SessionOut:
    conv = _require_conversations()
    return SessionOut(**conv.create_session(owner_id=user["id"]))


@app.get("/sessions/{session_id}/messages", response_model=SessionMessages)
def get_session_messages(
    session_id: str,
    limit: int | None = Query(None, ge=1, le=1000),
    before_id: int | None = Query(None, ge=1),
    user: dict = Depends(_current_user),
) -> SessionMessages:
    conv = _require_conversations()
    session = conv.get_session(session_id, user["id"])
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
def rename_session(session_id: str, req: SessionRename, user: dict = Depends(_current_user)) -> SessionOut:
    conv = _require_conversations()
    try:
        session = conv.rename_session(session_id, req.title, user["id"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if session is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return SessionOut(**session)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, user: dict = Depends(_current_user)) -> Response:
    conv = _require_conversations()
    if not conv.delete_session(session_id, user["id"]):
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    return Response(status_code=204)


def _prepare_ask(req: AskRequest, user: dict) -> tuple[str, list[dict]]:
    """两套问答接口共用：归属校验 → 会话历史 → 查询改写 → 文档检索。"""
    rt = _require_retriever()
    owner_id = user["id"]
    _check_doc_exists(req.doc_id, owner_id)
    history = _session_history(req.session_id, owner_id)
    rewritten = rewrite_question(req.question, history) if history else req.question
    hits = rt.search(rewritten, doc_id=req.doc_id, owner_id=owner_id)
    return rewritten, hits


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, user: dict = Depends(_current_user)) -> AskResponse:
    rewritten, hits = _prepare_ask(req, user)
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
                owner_id=user["id"],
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
    owner_id: str | None = None,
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
                owner_id=owner_id,
            )
        except Exception:
            logger.exception("保存会话消息失败 session_id=%s", req.session_id)
    yield "event: done\ndata: [DONE]\n\n"


@app.post("/ask/stream")
async def ask_stream(
    req: AskRequest, request: Request, user: dict = Depends(_current_user)
) -> StreamingResponse:
    rewritten, hits = _prepare_ask(req, user)
    prompt = build_prompt(rewritten, hits)
    sources = [Source(**_source_dict(h)) for h in hits]

    return StreamingResponse(
        stream_answer_events(request, req, rewritten, sources, prompt, owner_id=user["id"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
