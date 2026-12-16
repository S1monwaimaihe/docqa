import os
import sys

import httpx
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
URL = "https://api.deepseek.com/chat/completions"
MAX_CHARS = 40000


def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"[第{i}页]\n{text}")
    full = "\n\n".join(parts)
    if len(full) > MAX_CHARS:
        print(f"[warn] 文档 {len(full)} 字符，超过上限，截断到 {MAX_CHARS}")
        full = full[:MAX_CHARS]
    return full


def ask(question: str, context: str) -> None:
    prompt = (
        "你是文档问答助手。请只根据下面的资料回答问题，资料里没有就回答“资料中没有提到”，不要编造。"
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
    if len(sys.argv) < 3:
        print('用法: uv run python qa.py "data\\文档.pdf" "你的问题"')
        sys.exit(1)
    if not API_KEY:
        print("缺少 DEEPSEEK_API_KEY，请检查 .env 文件")
        sys.exit(1)
    pdf_path, question = sys.argv[1], " ".join(sys.argv[2:])
    context = load_pdf_text(pdf_path)
    print(f"[info] 已读取 {len(context)} 字符，开始提问...")
    ask(question, context)


main()
