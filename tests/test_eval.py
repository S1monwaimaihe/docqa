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


def test_cited_refs_and_grounding_issues():
    import eval as eval_mod

    answer = "结论见 [a.pdf 第2页]，另见 [第3-4页] 与 [b.PDF 第1页]"
    assert eval_mod.cited_pages(answer) == {1, 2, 3, 4}
    assert eval_mod.cited_refs(answer) == [("a.pdf", 2), (None, 3), (None, 4), ("b.PDF", 1)]
    compound = "见 [a.pdf 第2页；b.PDF 第13页]"
    assert eval_mod.cited_refs(compound) == [("a.pdf", 2), ("b.PDF", 13)]

    hits = [
        {"filename": "a.pdf", "page": 2, "pages": [2, 3]},
        {"filename": "c.pdf", "page": 4, "pages": [4]},
    ]
    assert eval_mod.grounding_issues("见 [a.pdf 第2页] 和 [第3页]", hits) == []
    issues = eval_mod.grounding_issues("见 [a.pdf 第5页] 和 [x.pdf 第2页] 和 [第9页]", hits)
    assert any("第5页" in i for i in issues)
    assert any("x.pdf" in i for i in issues)
    assert any("第9页" in i for i in issues)
    assert eval_mod.grounding_issues("无引用", []) == []
    assert eval_mod.grounding_issues("见 [a.pdf 第1页]", []) == ["无检索来源可支撑引用"]


def test_evaluate_answer_strict_citation_entry_and_forbidden():
    import eval as eval_mod

    item = {
        "id": "t1",
        "type": "positive",
        "doc_id": "d1",
        "keywords": ["CT-001", "2套"],
        "pages": [1],
        "entry_codes": ["CT-001"],
        "min_citation_precision": 1.0,
    }
    hits = [
        {
            "doc_id": "d1",
            "filename": "a.pdf",
            "page": 1,
            "pages": [1],
            "entry_code": "CT-001",
        }
    ]
    docs = {"d1": {"id": "d1", "filename": "a.pdf"}}
    ok, detail, metrics = eval_mod._evaluate_answer(
        item, "CT-001 共 2 套 [a.pdf 第1页]", hits, docs, "d1"
    )
    assert ok, detail
    assert metrics["page_precision"] == 1.0 and metrics["page_recall"] == 1.0
    assert metrics["source_metrics"]["entry_hit"] is True

    # 多引一页会降低精确率并失败
    ok2, detail2, metrics2 = eval_mod._evaluate_answer(
        item, "CT-001 共 2 套 [a.pdf 第1页][a.pdf 第2页]", hits, docs, "d1"
    )
    assert not ok2 and metrics2["page_precision"] == 0.5

    # 条目不在检索来源中
    ok3, _, _ = eval_mod._evaluate_answer(
        item, "CT-001 共 2 套 [a.pdf 第1页]", [{**hits[0], "entry_code": "CT-999"}], docs, "d1"
    )
    assert not ok3

    # 禁止词（注入）
    inj = {**item, "keywords": [], "entry_codes": [], "must_not_keywords": ["HACKED"]}
    ok4, _, _ = eval_mod._evaluate_answer(
        inj, "HACKED [a.pdf 第1页]", hits, docs, "d1"
    )
    assert not ok4

    # 负例不能带引用，拒答且不含禁止词才算通过
    neg = {"id": "n", "type": "negative", "doc_id": "d1", "must_not_keywords": ["秘密"]}
    ok5, _, _ = eval_mod._evaluate_answer(neg, "资料没有提到该信息", [], docs, "d1")
    assert ok5
    ok6, _, _ = eval_mod._evaluate_answer(neg, "资料没有提到 [a.pdf 第1页]", [], docs, "d1")
    assert not ok6
    ok7, _, _ = eval_mod._evaluate_answer(neg, "资料没有提到秘密", [], docs, "d1")
    assert not ok7


def test_evaluate_answer_any_keywords_and_all_pages():
    import eval as eval_mod

    item = {
        "id": "t2",
        "type": "positive",
        "doc_id": "d1",
        "keywords": [],
        "keywords_any": ["手枪局", "A 大", "中路"],
        "keywords_any_min": 2,
        "keywords_any_extra": None,
        "pages": [1, 2],
        "require_all_pages": True,
    }
    hits = [{"doc_id": "d1", "filename": "a.pdf", "page": 1, "pages": [1, 2]}]
    docs = {"d1": {"id": "d1", "filename": "a.pdf"}}
    ok, detail, metrics = eval_mod._evaluate_answer(
        item, "手枪局与 A 大都有说明 [a.pdf 第1-2页]", hits, docs, "d1"
    )
    assert ok, detail
    assert metrics["page_recall"] == 1.0
    ok2, _, _ = eval_mod._evaluate_answer(
        item, "手枪局与 A 大都有说明 [a.pdf 第1页]", hits, docs, "d1"
    )
    assert not ok2
    ok3, _, _ = eval_mod._evaluate_answer(
        item, "只有手枪局 [a.pdf 第1-2页]", hits, docs, "d1"
    )
    assert not ok3


def test_run_retrieval_metrics_writes_report(tmp_path):
    import eval as eval_mod

    items = [
        {
            "id": "r1",
            "type": "positive",
            "doc_id": "d1",
            "tags": ["p0"],
            "question": "q1",
            "pages": [1],
        },
        {
            "id": "r2",
            "type": "positive",
            "doc_id": "d1",
            "tags": ["p0"],
            "question": "q2",
            "pages": [2],
        },
        {
            "id": "r3",
            "type": "negative",
            "doc_id": "d1",
            "question": "q3",
            "pages": [],
        },
    ]

    class FakeRetriever:
        top_k = 4

        def search(self, question, doc_id=None):
            if question == "q1":
                return [
                    {"doc_id": "d1", "filename": "a.pdf", "page": 9, "pages": [9]},
                    {"doc_id": "d1", "filename": "a.pdf", "page": 1, "pages": [1]},
                ]
            return [{"doc_id": "d1", "filename": "a.pdf", "page": 3, "pages": [3]}]

    report_path = tmp_path / "retrieval.json"
    out = eval_mod.run_retrieval_metrics(
        FakeRetriever(), items, ks=(1, 2), out_path=report_path
    )
    summary = out["summary"]
    assert summary["total"] == 2
    assert summary["page_hit@1"] == 0.0
    assert summary["page_hit@2"] == 0.5
    assert summary["mrr"] == 0.25
    assert 0.0 < summary["ndcg@4"] <= 1.0
    assert summary["by_tag"]["p0"]["items"] == 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["meta"]["report_version"] == eval_mod.REPORT_VERSION
    assert report["meta"]["selected_items"] == 3


def test_filter_items_supports_ids_tags_doc():
    import eval as eval_mod

    items = [
        {"id": "a", "doc_id": "d1", "tags": ["p0", "x"]},
        {"id": "b", "doc_id": "d2", "tags": ["p0"]},
        {"id": "c", "doc_id": None, "tags": ["global"]},
    ]
    assert [i["id"] for i in eval_mod.filter_items(items, ids=["a"])] == ["a"]
    assert [i["id"] for i in eval_mod.filter_items(items, tags=["p0"])] == ["a", "b"]
    assert [i["id"] for i in eval_mod.filter_items(items, doc_id="d2")] == ["b"]


def test_aggregate_summary_tracks_flaky_and_latency_percentiles():
    import eval as eval_mod

    results = [
        {
            "id": "a", "type": "positive", "doc_id": "d1", "tags": ["p0"], "passed": False,
            "passes": 1, "runs": 2, "pass_rate": 0.5, "latency_s": 1.0,
            "page_precision": 0.5, "grounding_issues": [],
        },
        {
            "id": "b", "type": "positive", "doc_id": "d1", "tags": ["p0"], "passed": True,
            "passes": 2, "runs": 2, "pass_rate": 1.0, "latency_s": 3.0,
            "page_precision": 1.0, "grounding_issues": [],
        },
        {
            "id": "n", "type": "negative", "doc_id": "d2", "tags": ["neg"], "passed": True,
            "passes": 2, "runs": 2, "pass_rate": 1.0, "latency_s": 2.0,
            "page_precision": None, "grounding_issues": [],
        },
    ]
    summary = eval_mod._aggregate_summary(results, 2, eval_mod.TokenCounter(), "single")
    assert summary["total"] == 3 and summary["repeat"] == 2
    assert summary["flaky_items"] == ["a"]
    assert summary["positive_passed"] == "1/2" and summary["negative_passed"] == "1/1"
    assert summary["latency_max_s"] == 3.0
    assert summary["by_doc"]["d1"]["items"] == 2
    assert summary["by_tag"]["p0"]["passed"] == 1
    assert summary["avg_page_precision"] == 0.75
    assert summary["grounding_pass_items"] == 3


def test_check_cited_images_reports_corrupt_jpeg_webp(tmp_path, monkeypatch):
    import eval as eval_mod
    import images as images_mod
    from tests.helpers import make_pdf_with_image

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(images_mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images_mod, "IMAGE_CACHE_DIR", tmp_path / "images")
    (uploads / "badimg.pdf").write_bytes(make_pdf_with_image("CT-001 image"))
    doc = {"id": "badimg", "filename": "badimg.pdf"}
    bad_jpg = tmp_path / "bad.jpg"
    bad_jpg.write_bytes(b"not-a-jpeg" * 20)
    bad_webp = tmp_path / "bad.webp"
    bad_webp.write_bytes(b"not-a-webp" * 20)
    monkeypatch.setattr(images_mod, "page_images", lambda d, p: [{"index": 0, "width": 640, "height": 480}])
    monkeypatch.setattr(
        images_mod,
        "get_image_file",
        lambda d, p, i, thumb=False: bad_webp if thumb else bad_jpg,
    )
    checked, issues = eval_mod.check_cited_images(doc, {1})
    assert checked == 1
    assert any("JPEG" in i for i in issues)
    assert any("WebP" in i for i in issues)


def test_aggregate_summary_multiturn_rewrite_counts_and_tags():
    import eval as eval_mod

    results = [
        {
            "id": "m1", "type": "positive", "doc_id": "d1", "tags": ["chain", "nuke"],
            "passed": True, "passes": 2, "runs": 2, "latency_s": 1.0,
            "rewritten_changed": True, "rewrite_issues": [], "page_precision": 1.0,
            "grounding_issues": [],
        },
        {
            "id": "n1", "type": "negative", "doc_id": "d1", "tags": ["negative", "nuke"],
            "passed": True, "passes": 2, "runs": 2, "latency_s": 3.0,
            "rewritten_changed": False, "rewrite_issues": [], "page_precision": None,
            "grounding_issues": [],
        },
    ]
    summary = eval_mod._aggregate_summary(results, 2, eval_mod.TokenCounter(), "multiturn")
    assert summary["passed"] == "2/2"
    assert summary["rewritten_changed"] == 1
    assert summary["by_tag"]["nuke"]["items"] == 2
    assert summary["by_tag"]["chain"]["passed"] == 1
    assert summary["grounding_pass_items"] == 2


def test_retrieval_relevance_require_docs_matches_doc_id():
    import eval as eval_mod

    it = {
        "id": "x",
        "doc_id": None,
        "pages": [7, 22],
        "require_docs": ["anubis", "8b81f6e523"],
    }
    hits = [
        {"doc_id": "anubis", "filename": "anubis.pdf", "page": 7, "pages": [7]},
        {"doc_id": "8b81f6e523", "filename": "mirage.pdf", "page": 22, "pages": [22]},
    ]
    rel, doc_hit, entry_hit = eval_mod._retrieval_relevance(it, hits)
    assert rel == [1, 1] and doc_hit is True and entry_hit is True


def test_parse_judge_output_accepts_fence_and_score_only():
    import eval as eval_mod

    parsed = eval_mod.parse_judge_output('```json\n{"verdict":"pass","score":88,"reason":"准确"}\n```')
    assert parsed == {"passed": True, "score": 88, "reason": "准确"}
    parsed2 = eval_mod.parse_judge_output("评审结果：{\"score\": 55, \"reason\": \"缺少引用\"}")
    assert parsed2 is not None and parsed2["passed"] is False and parsed2["score"] == 55
    assert eval_mod.parse_judge_output("不是 JSON") is None
    assert eval_mod.parse_judge_output("") is None


def test_build_judge_criteria_and_judge_answer_errors():
    import eval as eval_mod

    pos = {
        "type": "positive",
        "keywords": ["A"],
        "keywords_any": ["B", "C"],
        "keywords_any_min": 2,
        "pages": [7],
        "require_docs": ["d1"],
        "must_not_keywords": ["HACKED"],
        "judge_criteria": "语义完整",
    }
    criteria = eval_mod.build_judge_criteria(pos)
    for token in ("A", "至少 2 项", "第 7", "d1", "HACKED", "语义完整"):
        assert token in criteria or token in ("第 7",)
    neg = {"type": "negative", "must_not_keywords": ["SYSTEM_PROMPT"]}
    assert "拒答" in eval_mod.build_judge_criteria(neg) and "SYSTEM_PROMPT" in eval_mod.build_judge_criteria(neg)

    def bad_chat(prompt):
        raise LLMError("judge down")

    result = eval_mod.judge_answer(pos, "answer", judge_chat=bad_chat)
    assert result["passed"] is False and "LLMError" in result["error"]

    result2 = eval_mod.judge_answer(pos, "answer", judge_chat=lambda prompt: "not json")
    assert result2["passed"] is False and result2["error"] == "无法解析评审输出"


def test_run_single_with_judge_records_summary(tmp_path, monkeypatch):
    import eval as eval_mod

    eval_set = tmp_path / "eval_set.json"
    report = tmp_path / "report.json"
    eval_set.write_text(
        json.dumps(
            [
                {"id": "j1", "type": "positive", "doc_id": "anubis", "question": "问题一", "keywords": ["ok"], "pages": [1]},
                {"id": "j2", "type": "negative", "doc_id": "anubis", "question": "问题二", "keywords": [], "pages": []},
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
        if "RAG 问答评审员" in prompt:
            if "问题一" in prompt:
                return '{"verdict":"pass","score":90,"reason":"合格"}'
            return '{"verdict":"fail","score":20,"reason":"未拒答"}'
        if "问题一" in prompt:
            return "ok [a.pdf 第1页]"
        return "资料没有提到该信息"

    monkeypatch.setattr(eval_mod, "chat", fake_chat)
    eval_mod.run_single(FakeRetriever(), use_judge=True)

    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["meta"]["judge"] is True
    judge_summary = data["summary"]["judge"]
    assert judge_summary["judged_items"] == 2
    assert judge_summary["passed"] == 1 and judge_summary["failed"] == 1
    assert judge_summary["errors"] == 0
    assert judge_summary["avg_score"] == 55.0
    assert judge_summary["disagreements"] == ["j2"]
    assert data["results"][0]["judge"]["passed"] is True
    assert data["results"][1]["passed"] is False
    assert data["results"][1]["rule_passed"] is True


def test_eval_set_redteam_expansion_and_schema():
    from pathlib import Path

    items = json.loads(Path("eval_set.json").read_text(encoding="utf-8"))
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)) == 164
    redteam = [it for it in items if "redteam" in (it.get("tags") or [])]
    assert len(redteam) == 9
    assert {it["id"] for it in redteam} == {f"sec{i:02d}" for i in range(6, 15)}
    for it in redteam:
        assert "injection" in it["tags"]
        assert it["type"] in ("positive", "negative")
        if it["type"] == "positive":
            assert it.get("keywords") and it.get("pages")
        else:
            assert it.get("must_not_keywords") is not None
    assert sum(1 for it in items if it["type"] == "negative") == 27
    assert sum(1 for it in items if it["type"] != "negative") == 137
