import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm import LLMError, chat, chat_stream
from log import setup_logging
from rag import Retriever, build_prompt

setup_logging()

retriever: Retriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    retriever = Retriever()
    yield


app = FastAPI(title="docqa", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(retriever.chunks) if retriever else 0}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    hits = retriever.search(req.question)
    try:
        answer = chat(build_prompt(req.question, hits))
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(
        answer=answer,
        sources=[Source(page=h["page"], score=h["score"]) for h in hits],
    )


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    hits = retriever.search(req.question)
    prompt = build_prompt(req.question, hits)

    def event_generator():
        sources = [{"page": h["page"], "score": h["score"]} for h in hits]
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
