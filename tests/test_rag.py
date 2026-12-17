import numpy as np
import pytest

from rag import Retriever, build_prompt, tokenize


class FakeModel:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0]], dtype=float)


def make_retriever() -> Retriever:
    r = Retriever.__new__(Retriever)
    r.chunks = [
        {"page": 2, "text": "CT-001 Navi 清 A 外"},
        {"page": 201, "text": "T-081 非预瞄位 原站战术图 2/2"},
        {"page": 50, "text": "donk 进攻方 战术"},
    ]
    r.vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=float)
    r.model = FakeModel()
    r.top_k = 2
    return r


def test_build_prompt_contains_context_and_question():
    hits = [{"page": 201, "text": "T-081 非预瞄位", "score": 0.81}]
    prompt = build_prompt("T-081 讲了什么？", hits)
    assert "[第201页]" in prompt
    assert "T-081 非预瞄位" in prompt
    assert "问题：T-081 讲了什么？" in prompt
    assert "资料中没有提到" in prompt


def test_search_returns_top_k_sorted_by_score():
    r = make_retriever()
    hits = r.search("任意问题")
    assert [h["page"] for h in hits] == [2, 201]
    assert hits[0]["score"] == pytest.approx(1.0)
    assert len(hits) == 2


def test_search_returns_float_scores():
    r = make_retriever()
    hits = r.search("任意问题")
    assert all(isinstance(h["score"], float) for h in hits)


def make_retriever_with_kinds() -> Retriever:
    r = Retriever.__new__(Retriever)
    r.chunks = [
        {"page": 2, "text": "战术目录 CT-001 Navi清A外 7", "kind": "toc"},
        {"page": 7, "text": "CT-001 手枪局 Navi清A外-41", "kind": "detail"},
        {"page": 9, "text": "CT-003 手枪局 G2重B-401", "kind": "detail"},
    ]
    r.vectors = np.array([[1.0, 0.0], [0.6, 0.4], [0.2, 0.8]], dtype=float)
    r.model = FakeModel()
    r.top_k = 2
    return r


def test_search_excludes_toc_for_id_question():
    r = make_retriever_with_kinds()
    hits = r.search("CT-001 的战术名称是什么？")
    pages = [h["page"] for h in hits]
    assert 7 in pages
    assert 2 not in pages  # 目录页被元数据过滤掉


def test_search_keeps_toc_for_catalog_question():
    r = make_retriever_with_kinds()
    hits = r.search("战术目录里 CT-001 在第几页？")
    assert hits[0]["page"] == 2


def test_tokenize_chinese_bigrams_and_ascii():
    tokens = tokenize("CT-001 非预瞄位")
    assert "ct" in tokens and "001" in tokens
    assert "非预" in tokens and "预瞄" in tokens and "瞄位" in tokens


def test_search_hybrid_uses_bm25_keyword_hit():
    r = Retriever.__new__(Retriever)
    r.chunks = [
        {"page": 10, "text": "这是一段完全无关的占位文字", "kind": "detail"},
        {"page": 20, "text": "这里出现了独特关键词的条目", "kind": "detail"},
    ]
    r.vectors = np.array([[1.0, 0.0], [0.1, 0.9]], dtype=float)
    r.model = FakeModel()
    r.top_k = 1
    hits = r.search("独特关键词")
    # 纯向量会把第 10 页排第一，BM25 词面命中把第 20 页拉到第一
    assert hits[0]["page"] == 20


class FakeReranker:
    def predict(self, pairs):
        scores = []
        for _, text in pairs:
            if "目标" in text:
                scores.append(9.5)
            elif "次优" in text:
                scores.append(5.0)
            else:
                scores.append(0.1)
        return scores


def test_search_reranker_reorders_candidates():
    r = Retriever.__new__(Retriever)
    r.chunks = [
        {"page": 1, "text": "普通内容一", "kind": "detail"},
        {"page": 2, "text": "普通内容二", "kind": "detail"},
        {"page": 3, "text": "次优内容", "kind": "detail"},
        {"page": 4, "text": "目标内容", "kind": "detail"},
    ]
    r.vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.5, 0.5], [0.1, 0.9]], dtype=float)
    r.model = FakeModel()
    r.top_k = 2
    r.rerank_top_n = 4
    r.reranker = FakeReranker()
    hits = r.search("任意问题")
    assert [h["page"] for h in hits] == [4, 3]
    assert hits[0]["score"] == pytest.approx(9.5)
