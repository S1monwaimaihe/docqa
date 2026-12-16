import os
import sys

import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
URL = "https://api.deepseek.com/chat/completions"


def main() -> None:
    if len(sys.argv) < 2:
        print('用法: uv run python ask.py "你的问题"')
        sys.exit(1)
    if not API_KEY:
        print("缺少 DEEPSEEK_API_KEY，请检查 .env 文件")
        sys.exit(1)

    prompt = " ".join(sys.argv[1:])
    resp = httpx.post(
        URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    print(data["choices"][0]["message"]["content"])
    u = data["usage"]
    print(f"\n[tokens] prompt={u['prompt_tokens']} completion={u['completion_tokens']}")


main()
