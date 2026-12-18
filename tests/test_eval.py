import json
import logging

from llm import LLMError


def test_keyword_matching_ignores_whitespace_and_case():
    import eval as eval_mod

    assert eval_mod.has_all_keywords("有 2 套道具，编号 CT-001", ["2套", "ct-001"])
    assert not eval_mod.has_all_keywords("有 3 套道具", ["2套"])
    assert eval_mod.has_any_keyword("共有两套方案", ["两套", "2套"])
    assert not eval_mod.has_any_keyword("没有相关内容", ["两套", "2套"])


def test_run_single_continues_after_item_error_and_writes_report(tmp_path, monkeypatch):
    import eval as eval_mod

    eval_set = tmp_path / "eval_set.json"
    report = tmp_path / "report.json"
    eval_set.write_text(
        json.dumps(
            [
                {"id": "e1", "type": "positive", "doc_id": "anubis", "question": "第一个问题", "keywords": ["ok"], "pages": [1]},
                {"id": "e2", "type": "positive", "doc_id": "anubis", "question": "第二个问题", "keywords": ["ok"], "pages": [1]},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(eval_mod, "EVAL_SET", eval_set)
    monkeypatch.setattr(eval_mod, "REPORT", report)

    class FakeRetriever:
        def search(self, question, doc_id=None):
            return [{"page": 1, "text": "内容", "score": 0.9, "filename": "a.pdf"}]

    def fake_chat(prompt):
        if "第一个问题" in prompt:
            raise LLMError("上游挂了")
        return "ok [a.pdf 第1页]"

    monkeypatch.setattr(eval_mod, "chat", fake_chat)
    llm_logger = logging.getLogger("docqa.llm")
    handlers_before = len(llm_logger.handlers)

    eval_mod.run_single(FakeRetriever())

    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["total"] == 2
    assert data["summary"]["positive_passed"] == "1/2"
    assert data["summary"]["errors"] == 1
    assert data["results"][0]["passed"] is False
    assert "LLMError" in data["results"][0]["error"]
    assert data["results"][1]["passed"] is True
    assert data["results"][1]["cited_pages"] == [1]
    assert len(llm_logger.handlers) == handlers_before


def test_cleanup_fixture_docs_deletes_created_and_refreshes():
    import eval as eval_mod

    class FakeStore:
        def __init__(self):
            self.deleted = []

        def delete_document(self, doc_id):
            self.deleted.append(doc_id)
            return doc_id == "orion"

    class FakeRetriever:
        def __init__(self):
            self.store = FakeStore()
            self.refreshed = 0

        def refresh(self):
            self.refreshed += 1

    r = FakeRetriever()
    eval_mod.cleanup_fixture_docs(r, [])
    assert r.store.deleted == [] and r.refreshed == 0
    eval_mod.cleanup_fixture_docs(r, ["orion", "missing"])
    assert r.store.deleted == ["orion", "missing"]
    assert r.refreshed == 1
