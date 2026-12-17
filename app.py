import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingest import UPLOAD_DIR, doc_id_from_bytes, ingest_pdf
from llm import LLMError, chat, chat_stream
from log import setup_logging
from rag import Retriever, build_prompt
from store import DuplicateDocumentError

setup_logging()

retriever: Retriever | None = None
upload_lock = threading.Lock()
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    retriever = Retriever()
    yield


app = FastAPI(title="docqa", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    doc_id: str | None = Field(default=None, max_length=64)


class Source(BaseModel):
    page: int
    score: float
    doc_id: str = ""
    filename: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class DocumentOut(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: str


class DocumentList(BaseModel):
    documents: list[DocumentOut]


def _source_dict(h: dict) -> dict:
    return {
        "page": h["page"],
        "score": h["score"],
        "doc_id": h.get("doc_id", ""),
        "filename": h.get("filename", ""),
    }


def _check_doc_exists(doc_id: str | None) -> None:
    if doc_id and retriever is not None and getattr(retriever, "store", None) is not None:
        if retriever.store.get_document(doc_id) is None:
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(retriever.chunks) if retriever else 0}


@app.get("/documents", response_model=DocumentList)
def list_documents() -> DocumentList:
    docs = retriever.store.list_documents() if retriever is not None else []
    return DocumentList(documents=[DocumentOut(**d) for d in docs])


@app.post("/documents", status_code=201, response_model=DocumentOut)
def upload_document(file: UploadFile = File(...)) -> DocumentOut:
    if retriever is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 文件")
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件内容为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件过大（上限 50MB）")
    doc_id = doc_id_from_bytes(data)
    with upload_lock:
        try:
            doc = ingest_pdf(
                data,
                filename,
                doc_id,
                retriever.store,
                retriever.model,
                save_file=True,
                replace=False,
            )
        except DuplicateDocumentError as exc:
            raise HTTPException(status_code=409, detail=f"文档已存在: {exc.existing_id}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF 解析失败: {exc}") from exc
        retriever.refresh()
    return DocumentOut(**doc)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> Response:
    if retriever is None:
        raise HTTPException(status_code=503, detail="服务尚未就绪")
    with upload_lock:
        if not retriever.store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
        (UPLOAD_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
        retriever.refresh()
    return Response(status_code=204)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    _check_doc_exists(req.doc_id)
    hits = retriever.search(req.question, doc_id=req.doc_id)
    try:
        answer = chat(build_prompt(req.question, hits))
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(answer=answer, sources=[Source(**_source_dict(h)) for h in hits])


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    _check_doc_exists(req.doc_id)
    hits = retriever.search(req.question, doc_id=req.doc_id)
    prompt = build_prompt(req.question, hits)

    def event_generator():
        sources = [_source_dict(h) for h in hits]
        yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"
        try:
            for delta in chat_stream(prompt):
                yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
        except LLMError as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
