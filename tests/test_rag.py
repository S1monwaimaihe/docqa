import numpy as np
import pytest

from rag import Retriever, build_prompt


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
