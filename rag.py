import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder, SentenceTransformer

DATA_DIR = Path("data")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
TOP_K = 4
RERANK_TOP_N = 15
ID_RE = re.compile(r"(?:CT|T)-\d{3}")
ID_BOOST = 0.5
logger = logging.getLogger("docqa.rag")
# 问题里出现这些词时允许检索目录/封面等导航页，否则过滤掉 toc 避免目录页稀释结果
CATALOG_HINTS = (
    "目录", "条目", "收录", "共有", "一共", "多少", "第一个", "首个",
    "标题", "地图", "命名", "顺序", "清单", "总览",
)
# 混合检索：BM25（中文按二元组分词）+ 向量检索，RRF 融合
TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for seg in TOKEN_RE.findall(text.lower()):
        if "\u4e00" <= seg[0] <= "\u9fff":
            if len(seg) == 1:
                tokens.append(seg)
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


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
        self.rerank_top_n = RERANK_TOP_N
        self.reranker = None
        # 默认关闭重排序：评估中纯重排序使 hit@1 0.969→0.844、MRR 0.984→0.917，且增加约 1.4s/次 CPU 延迟
        # 需要时可设 USE_RERANKER=1 开启（模型 BAAI/bge-reranker-base）
        use_reranker = os.environ.get("USE_RERANKER", "0").strip().lower() in ("1", "true", "on", "yes")
        if use_reranker:
            cached_rr = all(
                isinstance(try_to_load_from_cache(RERANK_MODEL, f), str)
                for f in ("config.json", "model.safetensors")
            )
            try:
                self.reranker = CrossEncoder(RERANK_MODEL, local_files_only=cached_rr)
            except Exception as exc:  # 模型缺失/网络不通时降级为混合检索，不阻断服务启动
                logger.warning("重排序模型不可用，降级为纯混合检索: %s", exc)

    def _ensure_bm25(self) -> None:
        if hasattr(self, "_doc_tfs"):
            return
        self._doc_tfs: list[Counter] = []
        self._doc_lens: list[int] = []
        df: dict[str, int] = {}
        for chunk in self.chunks:
            tokens = tokenize(chunk["text"])
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(tokens))
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1
        self._df = df
        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)

    def _bm25_scores(self, question: str) -> np.ndarray:
        self._ensure_bm25()
        n = len(self.chunks)
        scores = np.zeros(n, dtype=float)
        if self._avgdl == 0:
            return scores
        for tok in set(tokenize(question)):
            df = self._df.get(tok, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._doc_tfs):
                f = tf.get(tok, 0)
                if f:
                    dl = self._doc_lens[i]
                    denom = f + BM25_K1 * (1 - BM25_B + BM25_B * dl / self._avgdl)
                    scores[i] += idf * f * (BM25_K1 + 1) / denom
        return scores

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
        if allow_catalog:
            candidates = list(range(len(self.chunks)))
        elif ids:
            candidates = [i for i, c in enumerate(self.chunks) if c.get("kind", "detail") == "detail"]
        else:
            candidates = [i for i, c in enumerate(self.chunks) if c.get("kind", "detail") != "toc"]
        if not candidates:
            return []

        # RRF 融合：向量排名 + BM25 排名（BM25 只给有词面命中的块贡献分数）
        dense_order = sorted(candidates, key=lambda i: -scores[i])
        dense_rank = {i: r + 1 for r, i in enumerate(dense_order)}
        bm25 = self._bm25_scores(question)
        sparse_order = sorted((i for i in candidates if bm25[i] > 0), key=lambda i: -bm25[i])
        sparse_rank = {i: r + 1 for r, i in enumerate(sparse_order)}
        fused: dict[int, float] = {}
        for i in candidates:
            s = DENSE_WEIGHT / (RRF_K + dense_rank[i])
            if i in sparse_rank:
                s += SPARSE_WEIGHT / (RRF_K + sparse_rank[i])
            fused[i] = s
        order = sorted(candidates, key=lambda i: (-fused[i], -scores[i]))
        reranker = getattr(self, "reranker", None)
        if reranker is not None:
            # 粗召回 top-N 交给 CrossEncoder 精排，再取 top_k
            recall_n = max(self.top_k, getattr(self, "rerank_top_n", RERANK_TOP_N))
            shortlist = order[:recall_n]
            pairs = [(question, self.chunks[i]["text"]) for i in shortlist]
            raw_scores = reranker.predict(pairs)
            ranked = sorted(zip(shortlist, (float(s) for s in raw_scores)), key=lambda x: -x[1])[: self.top_k]
            return [
                {
                    "page": self.chunks[i]["page"],
                    "text": self.chunks[i]["text"],
                    "score": round(score, 4),
                }
                for i, score in ranked
            ]

        order = order[: self.top_k]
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
