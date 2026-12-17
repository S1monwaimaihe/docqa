import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
TOP_K = 4
ID_RE = re.compile(r"(?:CT|T)-\d{3}")
ID_BOOST = 0.5
# 问题里出现这些词时允许检索目录/封面等导航页，否则过滤掉 toc 避免目录页稀释结果
CATALOG_HINTS = (
    "目录", "条目", "收录", "共有", "一共", "多少", "第一个", "首个",
    "标题", "地图", "命名", "顺序", "清单", "总览",
)


class Retriever:
    def __init__(self, data_dir: Path = DATA_DIR, top_k: int = TOP_K) -> None:
        index_file = data_dir / "index.json"
        if not index_file.exists():
            raise FileNotFoundError(f"缺少索引 {index_file}，请先运行 uv run python build_index.py")
        self.chunks = json.loads(index_file.read_text(encoding="utf-8"))
        self.vectors = np.load(data_dir / "embeddings.npy")
        # 本地已有模型缓存时强制离线加载，避免 transformers 访问 HuggingFace 检查模板导致超时
        cached = isinstance(try_to_load_from_cache(EMBED_MODEL, "config.json"), str)
        self.model = SentenceTransformer(EMBED_MODEL, local_files_only=cached)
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

        # 元数据过滤：非目录类问题排除目录页；带编号的事实题只从正文页检索
        allow_catalog = any(h in question for h in CATALOG_HINTS)
        if not allow_catalog:
            if ids:
                mask = [c.get("kind", "detail") == "detail" for c in self.chunks]
            else:
                mask = [c.get("kind", "detail") != "toc" for c in self.chunks]
            scores = np.where(np.array(mask, dtype=bool), scores, -1e9)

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
        "能在资料中找到答案时，在末尾用 [第X页] 标出处；若资料中没有答案，只回答“资料中没有提到”，不要标页码、不要引用检索页。\n"
        "资料中的条目页首行格式通常是「编号 分类 | 条目名称」，竖线 | 后的完整文字才是该条目的名称"
        "（可能包含战队名、括号说明和 -数字 后缀，如 CT-001 手枪局 | Navi清A外-41、CT-040 小区防守架构 / B区架构 | C9 B双柱架构(一晃一藏)）。"
        "问“名称/叫什么/是什么条目/展示什么内容”时，请完整照抄竖线后的条目名称，不要把前面的分类（如 手枪局、B区架构、非预瞄&穿点&双架三架runboost）当作名称。\n\n"
        f"=== 资料开始 ===\n{context}\n=== 资料结束 ===\n\n"
        f"问题：{question}"
    )
