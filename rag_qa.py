import json
import os
import sys
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
URL = "https://api.deepseek.com/chat/completions"
DATA = Path("data")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
TOP_K = 4


def retrieve(question, chunks, vectors, model):
    qv = model.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ qv
    order = np.argsort(-scores)[:TOP_K]
    return [{"page": chunks[i]["page"], "text": chunks[i]["text"], "score": float(scores[i])} for i in order]


def ask(question, hits):
    context = "\n\n".join(f"[第{h['page']}页]\n{h['text']}" for h in hits)
    prompt = (
        "你是文档问答助手。请只根据下面检索到的资料回答问题；资料里没有就回答“资料中没有提到”，不要编造。"
        "回答末尾用 [第X页] 标出依据的页码。\n\n"
        f"=== 资料开始 ===\n{context}\n=== 资料结束 ===\n\n"
        f"问题：{question}"
    )
    resp = httpx.post(
        URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    print(data["choices"][0]["message"]["content"])
    u = data["usage"]
    print(f"\n[tokens] prompt={u['prompt_tokens']} completion={u['completion_tokens']}")


def main() -> None:
    if len(sys.argv) < 2:
        print('用法: uv run python rag_qa.py "你的问题"')
        sys.exit(1)
    if not API_KEY:
        print("缺少 DEEPSEEK_API_KEY，请检查 .env 文件")
        sys.exit(1)
    if not (DATA / "index.json").exists():
        print("缺少 data/index.json，请先运行 uv run python build_index.py")
        sys.exit(1)

    chunks = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    vectors = np.load(DATA / "embeddings.npy")
    model = SentenceTransformer(EMBED_MODEL)
    question = " ".join(sys.argv[1:])

    hits = retrieve(question, chunks, vectors, model)
    print("[retrieved] " + " | ".join(f"第{h['page']}页 {h['score']:.3f}" for h in hits))
    ask(question, hits)


main()