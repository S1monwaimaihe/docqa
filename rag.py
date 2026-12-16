import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
TOP_K = 4
ID_RE = re.compile(r"(?:CT|T)-\d{3}")
ID_BOOST = 0.5


class Retriever:
    def __init__(self, data_dir: Path = DATA_DIR, top_k: int = TOP_K) -> None:
        index_file = data_dir / "index.json"
        if not index_file.exists():
            raise FileNotFoundError(f"缺少索引 {index_file}，请先运行 uv run python build_index.py")
        self.chunks = json.loads(index_file.read_text(encoding="utf-8"))
        self.vectors = np.load(data_dir / "embeddings.npy")
        self.model = SentenceTransformer(EMBED_MODEL)
        self.top_k = top_k

    def search(self, question: str) -> list[dict]:
        qv = self.model.encode([question], normalize_embeddings=True)[0]
        scores = (self.vectors @ qv).astype(float)

        ids = set(ID_RE.findall(question.upper()))
        if ids:
            for i, chunk in enumerate(self.chunks):
                text = chunk["text"].upper()
                if any(code in text for code in ids):
                    scores[i] += ID_BOOST

        order = np.argsort(-scores)[: self.top_k]
        return [
            {
                "page": self.chunks[i]["page"],
                "text": self.chunks[i]["text"],
                "score": round(float(scores[i]), 4),
            }
            for i in order
        ]


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[第{h['page']}页]\n{h['text']}" for h in hits)
    return (
        "你是文档问答助手。请只根据下面检索到的资料回答问题；资料里没有就回答“资料中没有提到”，不要编造。"
        "能在资料中找到答案时，在末尾用 [第X页] 标出处；若资料中没有答案，只回答“资料中没有提到”，不要标页码、不要引用检索页。\n\n"
        f"=== 资料开始 ===\n{context}\n=== 资料结束 ===\n\n"
        f"问题：{question}"
    )
