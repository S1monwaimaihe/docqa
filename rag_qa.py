import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from llm import LLMError, chat
from log import setup_logging

DATA = Path("data")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
TOP_K = 4


def retrieve(question, chunks, vectors, model):
    qv = model.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ qv
    order = np.argsort(-scores)[:TOP_K]
    return [
        {"page": chunks[i]["page"], "text": chunks[i]["text"], "score": float(scores[i])}
        for i in order
    ]


def build_prompt(question, hits) -> str:
    context = "\n\n".join(f"[第{h['page']}页]\n{h['text']}" for h in hits)
    return (
        "你是文档问答助手。请只根据下面检索到的资料回答问题；资料里没有就回答“资料中没有提到”，不要编造。"
        "能在资料中找到答案时，在末尾用 [第X页] 标出处；若资料中没有答案，只回答“资料中没有提到”，不要标页码、不要引用检索页。\n\n"
        f"=== 资料开始 ===\n{context}\n=== 资料结束 ===\n\n"
        f"问题：{question}"
    )


def main() -> None:
    setup_logging()
    if len(sys.argv) < 2:
        print('用法: uv run python rag_qa.py "你的问题"')
        sys.exit(1)
    if not (DATA / "index.json").exists():
        print("缺少 data/index.json，请先运行 uv run python build_index.py")
        sys.exit(1)

    chunks = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    vectors = np.load(DATA / "embeddings.npy")
    question = " ".join(sys.argv[1:])

    model = SentenceTransformer(EMBED_MODEL)
    hits = retrieve(question, chunks, vectors, model)
    print("[retrieved] " + " | ".join(f"第{h['page']}页 {h['score']:.3f}" for h in hits))

    try:
        answer = chat(build_prompt(question, hits))
    except LLMError as exc:
        print(f"[error] 模型调用失败，请稍后重试或检查配置：{exc}")
        sys.exit(2)
    print(answer)


main()
