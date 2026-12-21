import asyncio
import csv
import html
import io
import json
import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import TOKEN_TTL_SECONDS, UserStore
from citations import grounding_issues
from config import settings
from conversation import ConversationStore
from entries import entry_schema_current
from images import backfill_source_paths, get_image_file, page_images, remove_document_images
from ingest import UPLOAD_DIR, doc_id_from_bytes, ingest_pdf
from ingest_gate import IngestBusyError, IngestGate
from llm import LLMError, chat, chat_stream
from log import setup_logging
from mailer import send_email
from metrics import metrics
from rag import Retriever, build_prompt
from rewrite import HISTORY_LIMIT, rewrite_question
from store import DuplicateDocumentError
from totp import generate_secret, provisioning_uri, verify_totp
from watcher import UploadWatcher

setup_logging()
logger = logging.getLogger("docqa.app")

retriever: Retriever | None = None
conversations: ConversationStore | None = None
users: UserStore | None = None
upload_watcher: UploadWatcher | None = None
upload_lock = threading.Lock()
upload_executor: ThreadPoolExecutor | None = None
upload_gate = IngestGate(
    max_active=1,
    max_waiting=settings.max_pending_uploads,
    wait_timeout=settings.upload_wait_timeout_seconds,
)
MAX_UPLOAD_BYTES = settings.max_upload_bytes
COOKIE_NAME = "docqa_token"


def _metrics_db_path() -> str:
    if settings.metrics_db:
        return settings.metrics_db
    registry = settings.docqa_registry
    if not registry or registry == ":memory:":
        return ""
    return str(Path(registry).parent / "metrics.sqlite")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, conversations, users, upload_watcher, upload_executor
    upload_gate.reset()
    upload_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upload-job")
    metrics.attach_shared(_metrics_db_path())
    retriever = Retriever()
    conversations = ConversationStore()
    users = UserStore()
    try:
        users.fail_stale_upload_jobs(30)
    except Exception:
        logger.debug("清理陈旧上传任务失败", exc_info=True)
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
        if upload_executor is not None:
            try:
                upload_executor.shutdown(wait=True, cancel_futures=False)
            except Exception:
                logger.exception("关闭上传任务线程池失败")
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
    if settings.csrf_protection and request.method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
        auth = request.headers.get("Authorization", "")
        if not auth.lower().startswith("bearer "):
            origin = request.headers.get("origin")
            host = request.headers.get("host", "")
            allowed_hosts = {host.lower()} if host else set()
            forwarded = request.headers.get("x-forwarded-host", "")
            if forwarded:
                allowed_hosts.add(forwarded.split(",")[0].strip().lower())
            blocked = False
            if origin:
                try:
                    blocked = urlsplit(origin).netloc.lower() not in allowed_hosts
                except ValueError:
                    blocked = True
            fetch_site = request.headers.get("sec-fetch-site")
            if fetch_site and fetch_site not in ("same-origin", "none"):
                blocked = True
            if blocked:
                logger.warning("CSRF 校验拒绝 rid=%s %s %s origin=%s", rid, request.method, request.url.path, origin)
                return JSONResponse(status_code=403, content={"detail": "跨站请求被拒绝"})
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
    email: str = Field(default="", max_length=200)
    totp_code: str = Field(default="", max_length=16)


class UserOut(BaseModel):
    id: str
    username: str
    role: str
    created_at: str
    disabled: bool = False
    email: str = ""
    totp_enabled: bool = False


class AuditLogItem(BaseModel):
    id: int
    ts: str
    event: str
    actor_id: str = ""
    actor_username: str = ""
    target_id: str = ""
    target_username: str = ""
    ip: str = ""
    detail: str = ""


class AuditLogList(BaseModel):
    items: list[AuditLogItem]


class AuthResponse(BaseModel):
    token: str
    user: UserOut


class PasswordChangeRequest(BaseModel):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class AdminRoleUpdate(BaseModel):
    role: str = Field(pattern="^(admin|user)$")


class AdminDisabledUpdate(BaseModel):
    disabled: bool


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
    tags: list[str] = Field(default_factory=list)
    folder: str = ""
    shared: bool = False
    owner_username: str = ""


class DocumentUpdate(BaseModel):
    filename: str | None = Field(default=None, max_length=200)
    tags: list[str] | None = None
    folder: str | None = Field(default=None, max_length=80)


class DocumentShareRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class DocumentShareOut(BaseModel):
    username: str
    user_id: str
    created_at: str = ""


class DocumentSharesOut(BaseModel):
    shares: list[DocumentShareOut] = Field(default_factory=list)


class UploadJobOut(BaseModel):
    id: str
    filename: str
    size: int = 0
    status: str
    progress: int = 0
    doc_id: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class UploadJobsOut(BaseModel):
    jobs: list[UploadJobOut] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=-1, le=1)
    question: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=8000)
    comment: str = Field(default="", max_length=1000)
    session_id: str = Field(default="", max_length=40)
    doc_id: str = Field(default="", max_length=64)


class FeedbackOut(BaseModel):
    id: int
    ts: str
    username: str = ""
    session_id: str = ""
    question: str = ""
    answer: str = ""
    rating: int
    comment: str = ""
    doc_id: str = ""


class FeedbackList(BaseModel):
    items: list[FeedbackOut] = Field(default_factory=list)


class SessionShareOut(BaseModel):
    token: str
    url: str


class TotpCodeRequest(BaseModel):
    code: str = Field(min_length=4, max_length=12)


class TotpDisableRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class TotpSetupOut(BaseModel):
    secret: str
    uri: str


class ProfileUpdate(BaseModel):
    email: str = Field(default="", max_length=200)


class ForgotPasswordRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=200)


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=4, max_length=200)
    new_password: str = Field(min_length=1, max_length=128)


class ApiTokenCreate(BaseModel):
    name: str = Field(default="API Token", max_length=60)
    scopes: str = Field(default="read", pattern="^(read|write|read,write|write,read)$")


class ApiTokenOut(BaseModel):
    id: str
    name: str
    scopes: str
    created_at: str
    last_used_at: str | None = None
    revoked: bool = False
    token: str | None = None


class ApiTokenList(BaseModel):
    tokens: list[ApiTokenOut] = Field(default_factory=list)


class AdminUserCreate(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    role: str = Field(default="user", pattern="^(admin|user)$")
    email: str = Field(default="", max_length=200)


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
        store = retriever.store
        if owner_id is None:
            if store.get_document(doc_id) is None:
                raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        elif store.get_accessible_document(doc_id, owner_id) is None:
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")


def _doc_out(doc: dict) -> DocumentOut:
    owner_name = "legacy" if doc.get("owner_id") == "legacy" else ""
    if users is not None and doc.get("owner_id") and doc.get("owner_id") != "legacy":
        owner = users.get_user(str(doc["owner_id"]))
        if owner is not None:
            owner_name = owner["username"]
    return DocumentOut(
        id=doc["id"], filename=doc["filename"], pages=int(doc.get("pages", 0)),
        chunks=int(doc.get("chunks", 0)), created_at=doc["created_at"],
        tags=list(doc.get("tags") or []), folder=str(doc.get("folder") or ""),
        shared=bool(doc.get("shared", False)), owner_username=owner_name,
    )


def _validate_pdf_upload(filename: str, data: bytes) -> str:
    clean = Path(filename or "document.pdf").name
    if not clean.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 文件")
    if not data:
        raise HTTPException(status_code=400, detail="文件内容为空")
    max_bytes = settings.max_upload_bytes
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"文件过大（上限 {max_bytes // (1024 * 1024)}MB）")
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(status_code=400, detail="不是有效的 PDF 文件")
    return clean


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


def _rate_limit_or_429(prefix: str, request: Request, limit: int = 20, window: float = 60.0) -> None:
    """按 IP 的共享限流（SQLite，跨 worker 生效）。"""
    store = _require_users()
    if not store.rate_limit_allow(f"{prefix}:{_client_ip(request)}", limit, window):
        _audit("rate_limited", request=request, detail=f"{prefix};limit={limit}/{window:g}s")
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")


def _llm_daily_cost_usd() -> float:
    usage = metrics.daily_llm_usage()
    return round(
        int(usage["prompt_tokens"]) / 1_000_000 * max(0.0, settings.llm_price_input_per_1m)
        + int(usage["completion_tokens"]) / 1_000_000 * max(0.0, settings.llm_price_output_per_1m),
        6,
    )


def _ensure_llm_budget(request: Request, user: dict | None = None) -> None:
    """公开 Demo 的每日 LLM 成本上限（跨 worker 共享当日 token 用量）。"""
    budget = float(settings.llm_daily_budget_usd or 0.0)
    if budget <= 0:
        return
    cost = _llm_daily_cost_usd()
    if cost >= budget:
        _audit(
            "llm_budget_exceeded",
            actor=user,
            request=request,
            detail=f"cost_usd={cost:.4f};budget_usd={budget:.4f}",
        )
        raise HTTPException(
            status_code=429,
            detail="今日演示 LLM 额度已用完，请明天再试",
            headers={"Retry-After": "3600"},
        )


def _audit(
    event: str,
    *,
    actor: dict | None = None,
    target: dict | None = None,
    target_username: str = "",
    request: Request | None = None,
    detail: str = "",
) -> None:
    """写入用户库审计表并输出结构化日志；审计失败不影响主流程。"""
    payload = {
        "event": event,
        "actor": (actor or {}).get("username", ""),
        "target": (target or {}).get("username", target_username),
        "ip": _client_ip(request) if request is not None else "",
        "detail": detail,
    }
    logger.info("AUDIT %s", json.dumps(payload, ensure_ascii=False))
    if users is None:
        return
    try:
        users.add_audit(
            event,
            actor_id=str((actor or {}).get("id", "")),
            actor_username=str((actor or {}).get("username", "")),
            target_id=str((target or {}).get("id", "")),
            target_username=str((target or {}).get("username", target_username)),
            ip=_client_ip(request) if request is not None else "",
            detail=detail,
        )
    except Exception:
        logger.warning("写入审计日志失败 event=%s", event, exc_info=True)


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
    store = _require_users()
    user = store.verify_token(token)
    api_scopes: set[str] | None = None
    if user is None and token.startswith("dq_"):
        verified = store.verify_api_token(token)
        if verified is not None:
            user, api_scopes = verified
            if "write" not in api_scopes and request.method.upper() not in ("GET", "HEAD", "OPTIONS"):
                raise HTTPException(status_code=403, detail="该 API Token 只有只读权限")
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="登录已失效，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.user_id = user["id"]
    if api_scopes is not None:
        request.state.api_scopes = sorted(api_scopes)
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


def _storage_probe() -> tuple[float, int | None, int | None]:
    ready = 1.0
    try:
        store = getattr(retriever, "store", None)
        if store is None:
            ready = 0.0
        else:
            store.ping()
        if conversations is not None:
            conversations.ping()
        if users is not None:
            users.ping()
    except Exception:
        ready = 0.0
    free: int | None = None
    total: int | None = None
    try:
        registry = settings.docqa_registry
        base = Path("data") if registry == ":memory:" else Path(registry).expanduser().parent
        probe = base if base.exists() else Path(".")
        usage = shutil.disk_usage(str(probe))
        free, total = int(usage.free), int(usage.total)
    except OSError:
        pass
    return ready, free, total


@app.get("/metrics")
def get_metrics() -> PlainTextResponse:
    pages, entries = _chunk_counts(retriever)
    store = getattr(retriever, "store", None)
    docs = len(store.list_documents()) if store is not None else 0
    sessions = len(conversations.list_sessions()) if conversations is not None else 0
    ready, free, total = _storage_probe()
    return PlainTextResponse(
        metrics.render(
            chunks=pages,
            entries=entries,
            documents=docs,
            sessions=sessions,
            input_price_per_1m=settings.llm_price_input_per_1m,
            output_price_per_1m=settings.llm_price_output_per_1m,
            storage_ready=ready,
            disk_free_bytes=free,
            disk_total_bytes=total,
        ),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/auth/register", status_code=201, response_model=AuthResponse)
def auth_register(req: AuthRequest, request: Request, response: Response) -> AuthResponse:
    _rate_limit_or_429("register", request)
    store = _require_users()
    if not settings.allow_registration and store.count_users() > 0:
        raise HTTPException(status_code=403, detail="当前已关闭新用户注册")
    email = (req.email or "").strip()
    if email and ("@" not in email or "." not in email.split("@")[-1]):
        raise HTTPException(status_code=400, detail="邮箱格式不正确")
    try:
        user, first = store.register(req.username, req.password, email=email)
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
    _audit("register", actor=user, target=user, request=request, detail="first_admin" if first else "user")
    return _auth_response(response, user)


@app.post("/auth/login", response_model=AuthResponse)
def auth_login(req: AuthRequest, request: Request, response: Response) -> AuthResponse:
    _rate_limit_or_429("login", request)
    store = _require_users()
    remaining = store.login_lock_remaining(req.username)
    if remaining > 0:
        _audit("login_locked", target_username=req.username.strip(), request=request)
        raise HTTPException(
            status_code=429,
            detail=f"登录失败次数过多，请 {remaining} 秒后再试",
            headers={"Retry-After": str(remaining)},
        )
    user = store.authenticate(req.username, req.password)
    if user is None:
        remaining = store.login_lock_remaining(req.username)
        if remaining > 0:
            _audit("login_locked", target_username=req.username.strip(), request=request)
            raise HTTPException(
                status_code=429,
                detail=f"登录失败次数过多，请 {remaining} 秒后再试",
                headers={"Retry-After": str(remaining)},
            )
        _audit("login_failed", target_username=req.username.strip(), request=request)
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if user.get("totp_enabled"):
        secret = store.get_totp_secret(user["id"])
        if not verify_totp(secret, req.totp_code):
            _audit("login_failed", target_username=req.username.strip(), request=request, detail="totp")
            raise HTTPException(status_code=401, detail="两步验证码错误或缺失")
    _audit("login_success", actor=user, target=user, request=request)
    return _auth_response(response, user)


@app.post("/auth/logout")
def auth_logout(request: Request, response: Response) -> dict:
    token = _request_token(request)
    if token and users is not None:
        user = users.verify_token(token)
        if user is not None:
            users.revoke_tokens(user["id"])
            _audit("logout", actor=user, target=user, request=request)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/auth/me", response_model=UserOut)
def auth_me(user: dict = Depends(_current_user)) -> UserOut:
    return UserOut(**user)


@app.patch("/auth/profile", response_model=UserOut)
def auth_update_profile(
    req: ProfileUpdate, request: Request, user: dict = Depends(_current_user)
) -> UserOut:
    email = req.email.strip()
    if email and ("@" not in email or "." not in email.split("@")[-1]):
        raise HTTPException(status_code=400, detail="邮箱格式不正确")
    store = _require_users()
    try:
        updated = store.set_email(user["id"], email)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit("profile_updated", actor=updated, target=updated, request=request)
    return UserOut(**updated)


@app.post("/auth/password", response_model=AuthResponse)
def auth_change_password(
    req: PasswordChangeRequest,
    request: Request,
    response: Response,
    user: dict = Depends(_current_user),
) -> AuthResponse:
    try:
        updated = _require_users().change_password(user["id"], req.old_password, req.new_password)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=message) from exc
    _audit("password_changed", actor=updated, target=updated, request=request)
    return _auth_response(response, updated)


@app.post("/auth/totp/setup", response_model=TotpSetupOut)
def auth_totp_setup(user: dict = Depends(_current_user)) -> TotpSetupOut:
    store = _require_users()
    fresh = store.get_user(user["id"])
    if fresh is None or fresh.get("totp_enabled"):
        raise HTTPException(status_code=400, detail="两步验证已开启")
    secret = generate_secret()
    store.set_totp(user["id"], secret, False)
    return TotpSetupOut(secret=secret, uri=provisioning_uri(secret, user["username"]))


@app.post("/auth/totp/enable")
def auth_totp_enable(req: TotpCodeRequest, request: Request, user: dict = Depends(_current_user)) -> dict:
    store = _require_users()
    fresh = store.get_user(user["id"])
    if fresh is None:
        raise HTTPException(status_code=401, detail="用户不存在")
    if fresh.get("totp_enabled"):
        raise HTTPException(status_code=400, detail="两步验证已开启")
    secret = store.get_totp_secret(user["id"])
    if not secret:
        raise HTTPException(status_code=400, detail="请先生成两步验证密钥")
    if not verify_totp(secret, req.code):
        raise HTTPException(status_code=400, detail="两步验证码错误")
    updated = store.set_totp(user["id"], secret, True)
    _audit("totp_enabled", actor=updated, target=updated, request=request)
    return {"ok": True, "totp_enabled": True}


@app.post("/auth/totp/disable")
def auth_totp_disable(req: TotpDisableRequest, request: Request, user: dict = Depends(_current_user)) -> dict:
    store = _require_users()
    fresh = store.get_user(user["id"])
    if fresh is None or not fresh.get("totp_enabled"):
        raise HTTPException(status_code=400, detail="两步验证未开启")
    if not store.check_password(user["id"], req.password):
        raise HTTPException(status_code=400, detail="密码错误")
    updated = store.set_totp(user["id"], "", False)
    _audit("totp_disabled", actor=updated, target=updated, request=request)
    return {"ok": True, "totp_enabled": False}


@app.post("/auth/forgot-password")
def auth_forgot_password(req: ForgotPasswordRequest, request: Request) -> dict:
    _rate_limit_or_429("forgot", request, limit=10, window=60.0)
    store = _require_users()
    ident = req.identifier.strip()
    user = store.get_by_username(ident)
    if user is None:
        lowered = ident.lower()
        user = next(
            (u for u in store.list_users() if u.get("email") and str(u["email"]).lower() == lowered),
            None,
        )
    generic = {"ok": True, "message": "如果账号存在且已绑定邮箱，重置链接已发送"}
    if user is None or not user.get("email"):
        return generic
    token = store.create_password_reset_token(user["id"])
    base = (settings.public_base_url or str(request.base_url)).rstrip("/")
    link = f"{base}/reset-password?token={token}"
    sent = send_email(
        str(user["email"]),
        "docqa 密码重置",
        f"请在 30 分钟内打开以下链接重置密码：\n{link}\n如非本人操作请忽略本邮件。",
    )
    _audit(
        "password_reset_requested",
        target=user,
        request=request,
        detail="email_sent" if sent else "email_not_configured",
    )
    return generic


@app.post("/auth/reset-password", response_model=AuthResponse)
def auth_reset_password(req: ResetPasswordRequest, response: Response) -> AuthResponse:
    store = _require_users()
    try:
        user = store.reset_password_with_token(req.token, req.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit("password_reset", actor=user, target=user)
    return _auth_response(response, user)


@app.post("/auth/tokens", status_code=201, response_model=ApiTokenOut)
def auth_create_api_token(
    req: ApiTokenCreate, request: Request, user: dict = Depends(_current_user)
) -> ApiTokenOut:
    store = _require_users()
    meta, raw = store.create_api_token(user["id"], req.name, req.scopes)
    _audit("api_token_created", actor=user, target=user, request=request, detail=f"scopes={meta['scopes']}")
    return ApiTokenOut(**meta, token=raw)


@app.get("/auth/tokens", response_model=ApiTokenList)
def auth_list_api_tokens(user: dict = Depends(_current_user)) -> ApiTokenList:
    tokens = _require_users().list_api_tokens(user["id"])
    return ApiTokenList(tokens=[ApiTokenOut(**t) for t in tokens])


@app.delete("/auth/tokens/{token_id}", status_code=204)
def auth_revoke_api_token(
    token_id: str, request: Request, user: dict = Depends(_current_user)
) -> Response:
    if not _require_users().revoke_api_token(token_id, user["id"]):
        raise HTTPException(status_code=404, detail="API Token 不存在")
    _audit("api_token_revoked", actor=user, target=user, request=request, detail=token_id)
    return Response(status_code=204)


@app.get("/admin/users", response_model=AdminUserList)
def admin_list_users(admin: dict = Depends(_require_admin)) -> AdminUserList:
    del admin
    return AdminUserList(users=[UserOut(**u) for u in _require_users().list_users()])


@app.post("/admin/users", status_code=201, response_model=UserOut)
def admin_create_user(req: AdminUserCreate, request: Request, admin: dict = Depends(_require_admin)) -> UserOut:
    try:
        user, _ = _require_users().register(req.username, req.password, role=req.role, email=req.email)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=409 if "已存在" in message else 400, detail=message) from exc
    _audit("admin_create_user", actor=admin, target=user, request=request, detail=f"role={req.role}")
    return UserOut(**user)


@app.patch("/admin/users/{user_id}/role", response_model=UserOut)
def admin_update_role(
    user_id: str,
    req: AdminRoleUpdate,
    request: Request,
    admin: dict = Depends(_require_admin),
) -> UserOut:
    try:
        updated = _require_users().set_role(user_id, req.role)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "不存在" in message else 400, detail=message) from exc
    _audit("admin_set_role", actor=admin, target=updated, request=request, detail=f"role={req.role}")
    return UserOut(**updated)


@app.patch("/admin/users/{user_id}/disabled", response_model=UserOut)
def admin_set_disabled(
    user_id: str,
    req: AdminDisabledUpdate,
    request: Request,
    admin: dict = Depends(_require_admin),
) -> UserOut:
    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="不能禁用当前登录账号")
    try:
        updated = _require_users().set_disabled(user_id, req.disabled)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "不存在" in message else 400, detail=message) from exc
    _audit(
        "admin_set_disabled",
        actor=admin,
        target=updated,
        request=request,
        detail=f"disabled={req.disabled}",
    )
    return UserOut(**updated)


@app.post("/admin/users/{user_id}/reset-password", response_model=AdminPasswordResetOut)
def admin_reset_password(
    user_id: str,
    req: AdminPasswordReset,
    request: Request,
    admin: dict = Depends(_require_admin),
) -> AdminPasswordResetOut:
    try:
        updated, password = _require_users().reset_password(user_id, req.new_password)
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=404 if "用户不存在" in message else 400, detail=message) from exc
    _audit("admin_reset_password", actor=admin, target=updated, request=request)
    return AdminPasswordResetOut(user=UserOut(**updated), password=password)


@app.get("/admin/audit", response_model=AuditLogList)
def admin_list_audit(
    limit: int = 200,
    admin: dict = Depends(_require_admin),
) -> AuditLogList:
    del admin
    items = _require_users().list_audit(limit)
    return AuditLogList(items=[AuditLogItem(**item) for item in items])


@app.delete("/admin/users/{user_id}", status_code=204)
def admin_delete_user(user_id: str, request: Request, admin: dict = Depends(_require_admin)) -> Response:
    if user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="不能删除当前登录账号")
    store = _require_users()
    target = store.get_user(user_id)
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
    _audit("admin_delete_user", actor=admin, target=target, target_username=user_id, request=request)
    return Response(status_code=204)


@app.get("/admin/audit/export")
def admin_export_audit(
    limit: int = 1000,
    admin: dict = Depends(_require_admin),
) -> PlainTextResponse:
    del admin
    items = _require_users().list_audit(limit)
    buf = io.StringIO()
    writer = csv.writer(buf)
    cols = ["id", "ts", "event", "actor_id", "actor_username", "target_id", "target_username", "ip", "detail"]
    writer.writerow(cols)
    for item in items:
        writer.writerow([item.get(c, "") for c in cols])
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="docqa-audit.csv"'},
    )


@app.get("/admin/feedback", response_model=FeedbackList)
def admin_list_feedback(limit: int = 200, admin: dict = Depends(_require_admin)) -> FeedbackList:
    del admin
    items = _require_users().list_feedback(limit)
    return FeedbackList(items=[FeedbackOut(**item) for item in items])


@app.get("/documents", response_model=DocumentList)
def list_documents(user: dict = Depends(_current_user)) -> DocumentList:
    if retriever is None:
        return DocumentList(documents=[])
    docs = retriever.store.list_accessible_documents(user["id"])
    return DocumentList(documents=[_doc_out(d) for d in docs])


@app.post("/documents", status_code=201, response_model=DocumentOut)
def upload_document(request: Request, file: UploadFile = File(...), user: dict = Depends(_current_user)) -> DocumentOut:
    _rate_limit_or_429("upload", request, limit=30, window=60.0)
    rt = _require_retriever()
    data = file.file.read()
    filename = _validate_pdf_upload(file.filename or "document.pdf", data)
    owner_id = user["id"]
    base_id = doc_id_from_bytes(data)
    doc_id = (
        rt.store.available_doc_id(base_id, owner_id)
        if hasattr(rt.store, "available_doc_id")
        else base_id
    )
    try:
        with upload_gate.slot():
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
                except TimeoutError as exc:
                    raise HTTPException(status_code=408, detail=str(exc)) from exc
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc
                rt.refresh()
    except IngestBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "5"}) from exc
    _audit("document_upload", actor=user, target_username=filename, request=request, detail=f"doc_id={doc_id}")
    return _doc_out(doc)


def _execute_upload_job(job_id: str, owner_id: str, filename: str, data: bytes, doc_id: str) -> None:
    store = users
    rt = retriever
    try:
        if store is None or rt is None:
            raise RuntimeError("服务尚未就绪")
        store.update_upload_job(job_id, status="processing", progress=10)
        with upload_gate.slot():
            with upload_lock:
                try:
                    doc = ingest_pdf(
                        data, filename, doc_id, rt.store, rt.model,
                        save_file=True, replace=False, owner_id=owner_id,
                    )
                except DuplicateDocumentError as exc:
                    raise ValueError(f"文档已存在: {exc.existing_id}") from exc
                rt.refresh()
        store.update_upload_job(job_id, status="succeeded", progress=100, doc_id=doc["id"])
        actor = store.get_user(owner_id)
        _audit(
            "document_upload", actor=actor, target_username=filename,
            detail=f"doc_id={doc['id']};job={job_id}",
        )
    except Exception as exc:
        logger.warning("异步上传任务失败 job=%s: %s", job_id, exc)
        if store is not None:
            store.update_upload_job(job_id, status="failed", progress=100, error=str(exc))


@app.post("/documents/uploads", status_code=202, response_model=UploadJobsOut)
def upload_documents_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    user: dict = Depends(_current_user),
) -> UploadJobsOut:
    _rate_limit_or_429("upload-batch", request, limit=20, window=60.0)
    rt = _require_retriever()
    store = _require_users()
    if not files:
        raise HTTPException(status_code=400, detail="请选择至少一个 PDF 文件")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="单次最多上传 20 个文件")
    validated: list[tuple[str, bytes]] = []
    for f in files:
        data = f.file.read()
        validated.append((_validate_pdf_upload(f.filename or "document.pdf", data), data))
    owner_id = user["id"]
    jobs: list[dict] = []
    for filename, data in validated:
        base_id = doc_id_from_bytes(data)
        doc_id = (
            rt.store.available_doc_id(base_id, owner_id)
            if hasattr(rt.store, "available_doc_id")
            else base_id
        )
        job_id = store.create_upload_job(owner_id, filename, len(data))
        job = store.get_upload_job(job_id, owner_id)
        if job is not None:
            jobs.append(job)
        if upload_executor is None:
            store.update_upload_job(job_id, status="failed", progress=100, error="服务尚未就绪")
        else:
            upload_executor.submit(_execute_upload_job, job_id, owner_id, filename, data, doc_id)
    refreshed = [store.get_upload_job(j["id"], owner_id) for j in jobs]
    return UploadJobsOut(jobs=[UploadJobOut(**j) for j in refreshed if j is not None])


@app.get("/upload-jobs", response_model=UploadJobsOut)
def list_upload_jobs(limit: int = 50, user: dict = Depends(_current_user)) -> UploadJobsOut:
    jobs = _require_users().list_upload_jobs(user["id"], limit=limit)
    return UploadJobsOut(jobs=[UploadJobOut(**j) for j in jobs])


@app.get("/upload-jobs/{job_id}", response_model=UploadJobOut)
def get_upload_job(job_id: str, user: dict = Depends(_current_user)) -> UploadJobOut:
    job = _require_users().get_upload_job(job_id, user["id"])
    if job is None:
        raise HTTPException(status_code=404, detail="上传任务不存在")
    return UploadJobOut(**job)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, request: Request, user: dict = Depends(_current_user)) -> Response:
    rt = _require_retriever()
    with upload_lock:
        if not rt.store.delete_document(doc_id, user["id"]):
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        (UPLOAD_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
        remove_document_images(doc_id)
        rt.refresh()
    _audit("document_delete", actor=user, target_username=doc_id, request=request, detail=f"doc_id={doc_id}")
    return Response(status_code=204)


@app.patch("/documents/{doc_id}", response_model=DocumentOut)
def update_document(
    doc_id: str, req: DocumentUpdate, request: Request, user: dict = Depends(_current_user)
) -> DocumentOut:
    rt = _require_retriever()
    try:
        updated = rt.store.update_document_meta(
            doc_id, user["id"], filename=req.filename, tags=req.tags, folder=req.folder
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    try:
        rt.refresh()
    except Exception:
        logger.debug("刷新索引缓存失败", exc_info=True)
    _audit("document_update", actor=user, target_username=updated["filename"], request=request, detail=f"doc_id={doc_id}")
    return _doc_out(updated)


@app.post("/documents/{doc_id}/replace", response_model=DocumentOut)
def replace_document(
    doc_id: str,
    request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(_current_user),
) -> DocumentOut:
    _rate_limit_or_429("document-replace", request, limit=20, window=60.0)
    rt = _require_retriever()
    existing = rt.store.get_document(doc_id, user["id"])
    if existing is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    data = file.file.read()
    filename = _validate_pdf_upload(file.filename or existing["filename"], data)
    owner_id = user["id"]
    try:
        with upload_gate.slot():
            with upload_lock:
                try:
                    doc = ingest_pdf(
                        data, filename, doc_id, rt.store, rt.model,
                        save_file=True, replace=True, owner_id=owner_id,
                    )
                except DuplicateDocumentError as exc:
                    raise HTTPException(status_code=409, detail=f"文档已存在: {exc.existing_id}") from exc
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc
                remove_document_images(doc_id)
                old_tags = existing.get("tags") or []
                old_folder = existing.get("folder") or ""
                if old_tags or old_folder:
                    rt.store.update_document_meta(doc_id, owner_id, tags=old_tags, folder=old_folder)
                rt.refresh()
    except IngestBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "5"}) from exc
    updated = rt.store.get_document(doc_id, owner_id) or doc
    _audit("document_replace", actor=user, target_username=updated["filename"], request=request, detail=f"doc_id={doc_id}")
    return _doc_out(updated)


@app.get("/documents/{doc_id}/shares", response_model=DocumentSharesOut)
def list_document_shares(doc_id: str, user: dict = Depends(_current_user)) -> DocumentSharesOut:
    rt = _require_retriever()
    store = _require_users()
    if rt.store.get_document(doc_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    out: list[DocumentShareOut] = []
    for row in rt.store.list_document_shares(doc_id, user["id"]):
        target = store.get_user(row["shared_with"])
        if target is not None:
            out.append(DocumentShareOut(username=target["username"], user_id=target["id"], created_at=row["created_at"]))
    return DocumentSharesOut(shares=out)


@app.post("/documents/{doc_id}/share", response_model=DocumentSharesOut, status_code=201)
def share_document(
    doc_id: str, req: DocumentShareRequest, request: Request, user: dict = Depends(_current_user)
) -> DocumentSharesOut:
    rt = _require_retriever()
    store = _require_users()
    if rt.store.get_document(doc_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    target = store.get_by_username(req.username.strip())
    if target is None:
        raise HTTPException(status_code=404, detail="目标用户不存在")
    if target["id"] == user["id"]:
        raise HTTPException(status_code=400, detail="不能共享给自己")
    rt.store.share_document(doc_id, user["id"], target["id"])
    _audit("document_share", actor=user, target=target, request=request, detail=f"doc_id={doc_id}")
    out = []
    for row in rt.store.list_document_shares(doc_id, user["id"]):
        u = store.get_user(row["shared_with"])
        if u is not None:
            out.append(DocumentShareOut(username=u["username"], user_id=u["id"], created_at=row["created_at"]))
    return DocumentSharesOut(shares=out)


@app.delete("/documents/{doc_id}/share/{username}", status_code=204)
def unshare_document(
    doc_id: str, username: str, request: Request, user: dict = Depends(_current_user)
) -> Response:
    rt = _require_retriever()
    store = _require_users()
    if rt.store.get_document(doc_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    target = store.get_by_username(username.strip())
    if target is None:
        raise HTTPException(status_code=404, detail="目标用户不存在")
    rt.store.unshare_document(doc_id, user["id"], target["id"])
    _audit("document_unshare", actor=user, target=target, request=request, detail=f"doc_id={doc_id}")
    return Response(status_code=204)


@app.get("/documents/{doc_id}/pages/{page}/images")
def list_page_images(doc_id: str, page: int, user: dict = Depends(_current_user)) -> dict:
    rt = _require_retriever()
    doc = rt.store.get_accessible_document(doc_id, user["id"])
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
    if rt.store.get_accessible_document(doc_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    data = rt.store.get_page(doc_id, page)
    if data is None:
        raise HTTPException(status_code=404, detail=f"页不存在: {doc_id} 第{page}页")
    return PageOut(**data)


@app.post("/feedback", status_code=201)
def submit_feedback(req: FeedbackRequest, request: Request, user: dict = Depends(_current_user)) -> dict:
    _rate_limit_or_429("feedback", request, limit=60, window=60.0)
    if req.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating 只能为 1（赞）或 -1（踩）")
    if not req.question.strip() and not req.answer.strip():
        raise HTTPException(status_code=400, detail="缺少反馈内容")
    fid = _require_users().add_feedback(
        user["id"], user["username"], rating=req.rating, question=req.question,
        answer=req.answer, comment=req.comment, session_id=req.session_id, doc_id=req.doc_id,
    )
    _audit("feedback", actor=user, request=request, detail=f"id={fid};rating={req.rating}")
    return {"ok": True, "id": fid}


@app.get("/admin/feedback/export")
def admin_export_feedback(
    limit: int = 1000, admin: dict = Depends(_require_admin)
) -> PlainTextResponse:
    del admin
    items = _require_users().list_feedback(limit)
    buf = io.StringIO()
    writer = csv.writer(buf)
    cols = ["id", "ts", "username", "session_id", "doc_id", "rating", "comment", "question", "answer"]
    writer.writerow(cols)
    for item in items:
        writer.writerow([item.get(c, "") for c in cols])
    return PlainTextResponse(
        buf.getvalue(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="docqa-feedback.csv"'},
    )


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


def _render_session_html(session: dict, messages: list[dict], *, auto_print: bool = False) -> str:
    title = html.escape(str(session.get("title") or "会话"))
    parts = [
        "<!doctype html><html lang=\"zh\"><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
        f"<title>{title}</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#111827;line-height:1.7}"
        ".msg{margin:14px 0;padding:10px 14px;border-radius:10px;border:1px solid #e5e7eb}"
        ".user{background:#f8fafc}.assistant{background:#fff}.role{font-size:12px;color:#6b7280;margin-bottom:4px}"
        ".content{white-space:pre-wrap;word-break:break-word}.src{font-size:12px;color:#2563eb;margin-top:6px}"
        "@media print{body{margin:0;max-width:none}.msg{break-inside:avoid}}"
        "</style></head><body>",
        f"<h1>{title}</h1>",
    ]
    for m in messages:
        role = "用户" if m.get("role") == "user" else "助手"
        content = html.escape(str(m.get("content") or ""))
        sources = m.get("sources") or []
        src_html = ""
        if sources:
            labels = []
            for src in sources:
                fn = html.escape(str(src.get("filename") or "文档"))
                pg = src.get("page") or ""
                labels.append(f"{fn} 第{html.escape(str(pg))}页")
            src_html = '<div class="src">来源：' + "；".join(labels) + "</div>"
        parts.append(
            f'<div class="msg {html.escape(str(m.get("role") or "assistant"))}">'
            f'<div class="role">{role}</div><div class="content">{content}</div>{src_html}</div>'
        )
    if auto_print:
        parts.append("<script>window.addEventListener('load',()=>window.print());</script>")
    parts.append("</body></html>")
    return "".join(parts)


@app.post("/sessions/{session_id}/share", response_model=SessionShareOut, status_code=201)
def share_session(
    session_id: str, request: Request, user: dict = Depends(_current_user)
) -> SessionShareOut:
    conv = _require_conversations()
    if conv.get_session(session_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    token = conv.create_share(session_id, user["id"])
    if token is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    _audit("session_share", actor=user, request=request, detail=f"session_id={session_id}")
    return SessionShareOut(token=token, url=f"/share/{token}")


@app.delete("/sessions/{session_id}/shares/{token}", status_code=204)
def revoke_session_share(
    session_id: str, token: str, request: Request, user: dict = Depends(_current_user)
) -> Response:
    conv = _require_conversations()
    if conv.get_session(session_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    if not conv.revoke_share(token, user["id"]):
        raise HTTPException(status_code=404, detail="分享链接不存在")
    _audit("session_unshare", actor=user, request=request, detail=f"session_id={session_id}")
    return Response(status_code=204)


@app.get("/sessions/{session_id}/export/html", response_class=HTMLResponse)
def export_session_html(
    session_id: str, print: int = 0, user: dict = Depends(_current_user)
) -> HTMLResponse:
    conv = _require_conversations()
    session = conv.get_session(session_id, user["id"])
    if session is None:
        raise HTTPException(status_code=404, detail=f"会话不存在: {session_id}")
    messages = conv.list_messages(session_id)
    return HTMLResponse(_render_session_html(session, messages, auto_print=bool(print)))


@app.get("/share/{token}", response_class=HTMLResponse)
def view_shared_session(token: str) -> HTMLResponse:
    conv = _require_conversations()
    shared = conv.get_shared(token)
    if shared is None:
        raise HTTPException(status_code=404, detail="分享链接不存在或已失效")
    session, messages = shared
    return HTMLResponse(_render_session_html(session, messages))


def _prepare_ask(req: AskRequest, user: dict) -> tuple[str, list[dict]]:
    """两套问答接口共用：归属校验 → 会话历史 → 查询改写 → 文档检索。"""
    rt = _require_retriever()
    owner_id = user["id"]
    _check_doc_exists(req.doc_id, owner_id)
    history = _session_history(req.session_id, owner_id)
    rewritten = rewrite_question(req.question, history) if history else req.question
    search_owner: str | None = owner_id
    if req.doc_id and getattr(rt, "store", None) is not None:
        doc = rt.store.get_accessible_document(req.doc_id, owner_id)
        if doc is not None and doc.get("owner_id") != owner_id:
            search_owner = None
    hits = rt.search(rewritten, doc_id=req.doc_id, owner_id=search_owner)
    return rewritten, hits


def _answer_with_grounding_retry(rewritten: str, hits: list[dict]) -> str:
    """调用 LLM 生成回答；引用无法溯源时自动重答一次，仍失败则选问题更少的结果。"""
    prompt = build_prompt(rewritten, hits)
    try:
        answer = chat(prompt)
    except LLMError as exc:
        metrics.record_llm(0, 0, ok=False)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not settings.grounding_retry or not hits:
        return answer
    issues = grounding_issues(answer, hits)
    if not issues:
        return answer
    logger.warning("回答引用校验未通过，自动重答一次: %s", issues[:3])
    retry_prompt = (
        prompt
        + "\n\n【引用校验】上一次回答引用了检索来源中不存在的文件名或页码。"
        "请只使用上方上下文列出的来源，严格按 [文件名.pdf 第X页] 标注引用；没有依据就回答资料中没有提到。"
    )
    try:
        retry = chat(retry_prompt)
    except LLMError:
        logger.warning("引用校验重答调用失败，回退首次回答", exc_info=True)
        return answer
    if not grounding_issues(retry, hits):
        logger.info("引用校验重答通过")
        return retry
    retry_issues = grounding_issues(retry, hits)
    if len(retry_issues) < len(issues):
        logger.info("引用校验重答问题更少，采用重答（%d -> %d）", len(issues), len(retry_issues))
        return retry
    logger.warning("引用校验重答仍失败，回退首次回答")
    return answer


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request, user: dict = Depends(_current_user)) -> AskResponse:
    _ensure_llm_budget(request, user)
    rewritten, hits = _prepare_ask(req, user)
    answer = _answer_with_grounding_retry(rewritten, hits)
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
    final_answer = "".join(parts)
    if settings.grounding_retry and sources:
        issues = grounding_issues(final_answer, [s.model_dump() for s in sources])
        if issues:
            logger.warning("流式回答引用校验未通过 session_id=%s: %s", req.session_id, issues[:3])
            yield f"event: warning\ndata: {json.dumps({'detail': '引用校验提示：部分引用未在检索来源中找到，请核对来源标注。', 'issues': issues[:5]}, ensure_ascii=False)}\n\n"
    if req.session_id and conversations is not None:
        try:
            conversations.add_turn(
                req.session_id,
                req.question,
                final_answer,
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
    _ensure_llm_budget(request, user)
    rewritten, hits = _prepare_ask(req, user)
    prompt = build_prompt(rewritten, hits)
    sources = [Source(**_source_dict(h)) for h in hits]

    return StreamingResponse(
        stream_answer_events(request, req, rewritten, sources, prompt, owner_id=user["id"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
