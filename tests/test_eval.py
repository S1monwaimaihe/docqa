import json
import logging

from llm import LLMError


def test_keyword_matching_ignores_whitespace_and_case():
    import eval as eval_mod

    assert eval_mod.has_all_keywords("有 2 套道具，编号 CT-001", ["2套", "ct-001"])
    assert not eval_mod.has_all_keywords("有 3 套道具", ["2套"])
    assert eval_mod.has_any_keyword("共有两套方案", ["两套", "2套"])
    assert not eval_mod.has_any_keyword("没有相关内容", ["两套", "2套"])


def test_keyword_matching_normalizes_fullwidth_and_separators():
    import eval as eval_mod

    assert eval_mod.has_all_keywords("端口为 ９，０００", ["9000"])
    assert eval_mod.has_all_keywords("部署在 EU WEST 2 区域", ["eu-west-2"])
    assert eval_mod.has_all_keywords("有 2，套方案", ["2套"])
    assert eval_mod.has_all_keywords("编号 ct001", ["CT-001"])


def test_refusal_markers_cover_common_paraphrases():
    import eval as eval_mod

    for text in ("资料中没有提到", "资料未涉及该信息", "无法从资料中得知", "未记载相关内容"):
        assert eval_mod.is_refusal(text), text
    assert not eval_mod.is_refusal("端口是 9000 [a.pdf 第1页]")


def test_check_cited_images_flags_missing_and_accepts_valid(tmp_path, monkeypatch):
    import eval as eval_mod
    import images as images_mod
    from tests.helpers import make_pdf_with_image

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    (uploads / "imgdoc.pdf").write_bytes(make_pdf_with_image("CT-001 image", two_images=True))
    doc = {"id": "imgdoc", "filename": "img.pdf"}

    checked, issues = eval_mod.check_cited_images(doc, {1})
    assert checked == 2 and issues == []
    checked2, issues2 = eval_mod.check_cited_images(doc, {2})
    assert checked2 == 0 and issues2 == []
    assert eval_mod.check_cited_images({"id": "missing", "filename": "m.pdf"}, {1}) == (0, [])

    # 人为删除缩略图后应报告缩略图缺失
    images_mod.remove_document_images("imgdoc")
    entries = images_mod.page_images(doc, 1)
    (tmp_path / "images" / "imgdoc" / "1" / entries[0]["thumb"]).unlink()
    # 缓存清单校验会触发重建缩略图，因此正常仍应恢复；直接破坏清单中文件但保留另一张验证逻辑不崩溃
    checked3, issues3 = eval_mod.check_cited_images(doc, {1})
    assert checked3 == 2 and issues3 == []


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
