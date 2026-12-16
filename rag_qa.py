import sys

from llm import LLMError, chat
from log import setup_logging
from rag import Retriever, build_prompt


def main() -> None:
    setup_logging()
    if len(sys.argv) < 2:
        print('用法: uv run python rag_qa.py "你的问题"')
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    retriever = Retriever()
    hits = retriever.search(question)
    print("[retrieved] " + " | ".join(f"第{h['page']}页 {h['score']:.3f}" for h in hits))
    try:
        answer = chat(build_prompt(question, hits))
    except LLMError as exc:
        print(f"[error] 模型调用失败，请稍后重试或检查配置：{exc}")
        sys.exit(2)
    print(answer)


main()
