import argparse
import json
import logging
import re
import time
import unicodedata
from pathlib import Path

from pypdf import PdfReader

import images as images_mod
from ingest import ingest_pdf
from llm import chat
from log import setup_logging
from rag import Retriever, build_prompt
from rewrite import rewrite_question

EVAL_SET = Path("eval_set.json")
REPORT = Path("data/eval_report.json")
MULTITURN_SET = Path("eval_multiturn.json")
MULTITURN_REPORT = Path("data/eval_multiturn_report.json")
FIXTURE_DOCS = {"orion": Path("fixtures/orion.pdf"), "8b81f6e523": Path("data/uploads/8b81f6e523.pdf")}
logger = logging.getLogger("docqa.eval")


def normalize_text(text: str) -> str:
    """关键词比较时忽略大小写、全半角、空白与常见分隔符（连字符/下划线/逗号）。"""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[\s,，\-–—_]+", "", norm)


REFUSAL_MARKERS = (
    "没有提到",
    "未提到",
    "未提及",
    "未涉及",
    "没有提供",
    "没有相关信息",
    "无法确定",
    "无法从资料",
    "没有记载",
    "未记载",
    "查无",
)


def is_refusal(answer: str) -> bool:
    norm = normalize_text(answer)
    return any(marker in norm for marker in REFUSAL_MARKERS)


def has_all_keywords(answer: str, keywords: list[str]) -> bool:
    norm = normalize_text(answer)
    return all(normalize_text(k) in norm for k in keywords)


def has_any_keyword(answer: str, keywords: list[str]) -> bool:
    norm = normalize_text(answer)
    return any(normalize_text(k) in norm for k in keywords)


def _short_err(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:240]


def ensure_fixture_docs(retriever: Retriever, items: list[dict], created: list[str] | None = None) -> list[str]:
    """入库评估夹具文档，返回本次新建的 doc_id 列表（供结束时清理）。"""
    if created is None:
        created = []
    needed = {it.get("doc_id", "anubis") for it in items}
    needed.discard(None)
    changed = False
    for doc_id in sorted(needed):
        pdf = FIXTURE_DOCS.get(doc_id)
        if pdf and pdf.exists() and retriever.store.get_document(doc_id) is None:
            ingest_pdf(
                pdf.read_bytes(),
                pdf.name,
                doc_id,
                retriever.store,
                retriever.model,
                save_file=False,
                replace=True,
            )
            created.append(doc_id)
            changed = True
    if changed:
        retriever.refresh()
    return created


def cleanup_fixture_docs(retriever: Retriever, created: list[str]) -> None:
    """删除评估期间新建的夹具文档，避免污染生产文档库。"""
    if not created:
        return
    changed = False
    for doc_id in created:
        try:
            if retriever.store.delete_document(doc_id):
                changed = True
        except Exception:
            logger.exception("清理评估夹具文档失败: %s", doc_id)
    if changed:
        try:
            retriever.refresh()
        except Exception:
            logger.exception("清理评估夹具后刷新检索失败")


class TokenCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def emit(self, record: logging.LogRecord) -> None:
        m = re.search(r"prompt_tokens=(\d+) completion_tokens=(\d+)", record.getMessage())
        if m:
            self.prompt_tokens += int(m.group(1))
            self.completion_tokens += int(m.group(2))


PAGE_RE = re.compile(r"第\s*(\d+(?:\s*[-–—、,，]\s*\d+)*)\s*页")


def cited_pages(answer: str) -> set[int]:
    pages: set[int] = set()
    for m in PAGE_RE.finditer(answer):
        raw = m.group(1)
        for sep in ("-", "–", "—", "、", ",", "，"):
            raw = raw.replace(sep, " ")
        nums = [int(x) for x in raw.split() if x.isdigit()]
        if len(nums) == 1:
            pages.add(nums[0])
        elif len(nums) >= 2:
            pages.update(range(nums[0], nums[-1] + 1))
    return pages


def _page_has_embedded_image(page) -> bool:
    try:
        xobjects = page.get("/Resources", {}).get("/XObject", {})
        for ref in xobjects.values():
            obj = ref.get_object()
            if obj.get("/Subtype") == "/Image":
                if (
                    int(obj.get("/Width", 0)) >= images_mod.MIN_IMAGE_SIDE
                    and int(obj.get("/Height", 0)) >= images_mod.MIN_IMAGE_SIDE
                ):
                    return True
    except Exception:
        return False
    return False


_PDF_CACHE: dict[tuple[str, int, int], PdfReader] = {}


def _get_pdf_reader(pdf: Path) -> PdfReader:
    """按路径 + size/mtime 缓存 PdfReader，避免每条题重复解析 26-31MB PDF。"""
    resolved = pdf.resolve()
    try:
        st = resolved.stat()
        key = (str(resolved), st.st_size, st.st_mtime_ns)
    except OSError:
        key = (str(resolved), 0, 0)
    cached = _PDF_CACHE.get(key)
    if cached is not None:
        return cached
    reader = PdfReader(str(pdf))
    _PDF_CACHE[key] = reader
    return reader


def check_cited_images(doc: dict, cited: set[int]) -> tuple[int, list[str]]:
    """校验“引用页有内嵌图则必须返回图片与缩略图”。"""
    if not cited:
        return 0, []
    pdf = images_mod.resolve_source_pdf(doc)
    if pdf is None:
        return 0, []
    try:
        reader = _get_pdf_reader(pdf)
    except Exception as exc:
        return 0, [f"源 PDF 读取失败: {exc}"]
    checked = 0
    issues: list[str] = []
    for page_no in sorted(cited):
        if page_no < 1 or page_no > len(reader.pages):
            continue
        if not _page_has_embedded_image(reader.pages[page_no - 1]):
            continue
        entries = images_mod.page_images(doc, page_no)
        if not entries:
            issues.append(f"第{page_no}页有内嵌图但未返回图片")
            continue
        checked += len(entries)
        for entry in entries:
            path = images_mod.get_image_file(doc, page_no, entry["index"])
            if path is None or path.stat().st_size < 100:
                issues.append(f"第{page_no}页图片{entry['index']}缺失或损坏")
            thumb = images_mod.get_image_file(doc, page_no, entry["index"], thumb=True)
            if thumb is None or thumb.stat().st_size < 100:
                issues.append(f"第{page_no}页缩略图{entry['index']}缺失")
    return checked, issues


def _eval_single_item(retriever: Retriever, it: dict, docs_by_id: dict[str, dict]) -> dict:
    doc_id = it.get("doc_id", "anubis")
    t0 = time.perf_counter()
    try:
        hits = retriever.search(it["question"], doc_id=doc_id)
        answer = chat(build_prompt(it["question"], hits))
        elapsed = time.perf_counter() - t0
        pages = cited_pages(answer)
        store = getattr(retriever, "store", None)
        doc_meta = (
            store.get_document(doc_id) if store is not None and doc_id is not None else None
        ) or {"id": doc_id or "", "filename": ""}
        img_checked, img_issues = check_cited_images(doc_meta, pages) if doc_id is not None else (0, [])
        if it["type"] == "negative":
            ok_flag = is_refusal(answer)
            detail = "拒答" if ok_flag else "疑似编造"
        else:
            kw_ok = has_all_keywords(answer, it.get("keywords", []))
            any_keywords = it.get("keywords_any", [])
            if any_keywords:
                kw_ok = kw_ok and has_any_keyword(answer, any_keywords)
            expected = set(it.get("pages", []))
            cite_ok = (expected <= pages) if it.get("require_all_pages") else bool(pages & expected)
            if it.get("require_docs"):
                for required in it["require_docs"]:
                    filename = docs_by_id.get(required, {}).get("filename", "")
                    if not ((filename and filename in answer) or required in answer):
                        cite_ok = False
            ok_flag = kw_ok and cite_ok
            detail = f"关键{'✓' if kw_ok else '✗'} 引用{'✓' if cite_ok else '✗'}"
        if img_issues:
            ok_flag = False
            detail = f"{detail} 图片✗"
            logger.warning("评估项 %s 图片校验失败: %s", it["id"], img_issues)
        rec = {
            "id": it["id"],
            "type": it["type"],
            "doc_id": doc_id,
            "question": it["question"],
            "passed": ok_flag,
            "detail": detail,
            "cited_pages": sorted(pages),
            "images_checked": img_checked,
            "image_issues": img_issues,
            "latency_s": round(elapsed, 2),
            "answer": answer,
        }
        if it.get("tags"):
            rec["tags"] = it["tags"]
        return rec
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        logger.warning("评估项 %s 失败: %s", it.get("id"), exc)
        return {
            "id": it.get("id", "?"),
            "type": it.get("type", "positive"),
            "doc_id": doc_id,
            "question": it.get("question", ""),
            "passed": False,
            "detail": f"ERROR: {_short_err(exc)}",
            "cited_pages": [],
            "images_checked": 0,
            "image_issues": [],
            "latency_s": elapsed,
            "answer": "",
            "error": _short_err(exc),
        }


def run_single(retriever: Retriever, repeat: int = 1) -> None:
    repeat = max(1, int(repeat))
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    counter = TokenCounter()
    llm_logger = logging.getLogger("docqa.llm")
    results: list[dict] = []
    created: list[str] = []
    try:
        ensure_fixture_docs(retriever, items, created)
        llm_logger.addHandler(counter)
        store = getattr(retriever, "store", None)
        docs_by_id = {d["id"]: d for d in store.list_documents()} if store is not None else {}
        for it in items:
            runs = [_eval_single_item(retriever, it, docs_by_id) for _ in range(repeat)]
            first = dict(runs[0])
            passes = sum(1 for r in runs if r["passed"])
            first["passes"] = passes
            first["runs"] = repeat
            first["pass_rate"] = round(passes / repeat, 3)
            first["passed"] = passes == repeat
            first["latency_s"] = round(sum(r["latency_s"] for r in runs) / repeat, 2)
            first["images_checked"] = sum(r.get("images_checked", 0) for r in runs)
            issues: list[str] = []
            for r in runs:
                for issue in r.get("image_issues", []):
                    if issue not in issues:
                        issues.append(issue)
            first["image_issues"] = issues
            if repeat > 1:
                first["detail"] = f"{first.get('detail', '')}（{passes}/{repeat} 通过）"
                if all("error" in r for r in runs):
                    first["error"] = runs[0]["error"]
            results.append(first)
            extra = f"  通过 {passes}/{repeat}" if repeat > 1 else ""
            print(
                f"[{it['id']}] {'PASS' if first['passed'] else 'FAIL'}  {first['detail']}  "
                f"引用={first['cited_pages']}  {first['latency_s']:.2f}s{extra}",
                flush=True,
            )

        pos = [r for r in results if r["type"] == "positive"]
        neg = [r for r in results if r["type"] == "negative"]
        n = len(results)
        summary = {
            "total": n,
            "repeat": repeat,
            "positive_passed": f"{sum(r['passed'] for r in pos)}/{len(pos)}",
            "negative_passed": f"{sum(r['passed'] for r in neg)}/{len(neg)}",
            "positive_pass_rate": round(
                sum(r.get("passes", int(r["passed"])) for r in pos) / (len(pos) * repeat), 3
            ) if pos else 0,
            "negative_pass_rate": round(
                sum(r.get("passes", int(r["passed"])) for r in neg) / (len(neg) * repeat), 3
            ) if neg else 0,
            "errors": sum(1 for r in results if "error" in r),
            "images_checked": sum(r.get("images_checked", 0) for r in results),
            "image_issues": sum(len(r.get("image_issues", [])) for r in results),
            "avg_latency_s": round(sum(r["latency_s"] for r in results) / n, 2) if n else 0,
            "avg_prompt_tokens": round(counter.prompt_tokens / (n * repeat)) if n else 0,
            "avg_completion_tokens": round(counter.completion_tokens / (n * repeat)) if n else 0,
            "total_prompt_tokens": counter.prompt_tokens,
            "total_completion_tokens": counter.completion_tokens,
        }
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(
            json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("\n===== 汇总 =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"报告已写入 {REPORT}")
    finally:
        llm_logger.removeHandler(counter)
        if created:
            for doc_id in created:
                try:
                    if retriever.store.delete_document(doc_id):
                        print(f"已清理评估夹具文档: {doc_id}", flush=True)
                except Exception as exc:
                    logger.warning("清理夹具文档失败 %s: %s", doc_id, exc)
            try:
                retriever.refresh()
            except Exception as exc:
                logger.warning("刷新索引失败: %s", exc)


def run_multiturn(retriever: Retriever) -> None:
    items = json.loads(MULTITURN_SET.read_text(encoding="utf-8"))
    counter = TokenCounter()
    llm_logger = logging.getLogger("docqa.llm")
    results: list[dict] = []
    created: list[str] = []
    try:
        ensure_fixture_docs(retriever, items, created)
        llm_logger.addHandler(counter)
        for it in items:
            doc_id = it.get("doc_id", "anubis")
            history = it.get("history", [])
            t0 = time.perf_counter()
            try:
                rewritten = rewrite_question(it["question"], history)
                hits = retriever.search(rewritten, doc_id=doc_id)
                answer = chat(build_prompt(rewritten, hits))
                elapsed = time.perf_counter() - t0
                pages = cited_pages(answer)
                kw_ok = has_all_keywords(answer, it.get("keywords", []))
                cite_ok = bool(pages & set(it.get("pages", [])))
                ok_flag = kw_ok and cite_ok
                detail = f"关键{'✓' if kw_ok else '✗'} 引用{'✓' if cite_ok else '✗'}"
                store = getattr(retriever, "store", None)
                doc_meta = (store.get_document(doc_id) if store is not None else None) or {"id": doc_id, "filename": ""}
                img_checked, img_issues = check_cited_images(doc_meta, pages)
                if img_issues:
                    ok_flag = False
                    detail = f"{detail} 图片✗"
                    logger.warning("多轮评估项 %s 图片校验失败: %s", it["id"], img_issues)
                results.append(
                    {
                        "id": it["id"],
                        "doc_id": doc_id,
                        "question": it["question"],
                        "rewritten_query": rewritten,
                        "rewritten_changed": rewritten != it["question"],
                        "passed": ok_flag,
                        "detail": detail,
                        "cited_pages": sorted(pages),
                        "images_checked": img_checked,
                        "image_issues": img_issues,
                        "latency_s": round(elapsed, 2),
                        "answer": answer,
                    }
                )
                print(
                    f"[{it['id']}] {'PASS' if ok_flag else 'FAIL'}  {detail}  引用={sorted(pages)}  "
                    f"改写={rewritten!r}  {elapsed:.2f}s",
                    flush=True,
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - t0, 2)
                logger.warning("多轮评估项 %s 失败: %s", it.get("id"), exc)
                detail = f"ERROR: {_short_err(exc)}"
                results.append(
                    {
                        "id": it.get("id", "?"),
                        "doc_id": doc_id,
                        "question": it.get("question", ""),
                        "rewritten_query": "",
                        "rewritten_changed": False,
                        "passed": False,
                        "detail": detail,
                        "cited_pages": [],
                        "images_checked": 0,
                        "image_issues": [],
                        "latency_s": elapsed,
                        "answer": "",
                        "error": _short_err(exc),
                    }
                )
                print(f"[{it.get('id', '?')}] ERROR  {detail}  {elapsed:.2f}s", flush=True)

        n = len(results)
        summary = {
            "total": n,
            "passed": f"{sum(r['passed'] for r in results)}/{n}",
            "rewrite_changed": sum(r["rewritten_changed"] for r in results),
            "errors": sum(1 for r in results if "error" in r),
            "images_checked": sum(r.get("images_checked", 0) for r in results),
            "image_issues": sum(len(r.get("image_issues", [])) for r in results),
            "avg_latency_s": round(sum(r["latency_s"] for r in results) / n, 2) if n else 0,
            # 含每轮改写调用 + 回答调用的总 token
            "avg_prompt_tokens": round(counter.prompt_tokens / n) if n else 0,
            "avg_completion_tokens": round(counter.completion_tokens / n) if n else 0,
            "total_prompt_tokens": counter.prompt_tokens,
            "total_completion_tokens": counter.completion_tokens,
        }
        MULTITURN_REPORT.parent.mkdir(exist_ok=True)
        MULTITURN_REPORT.write_text(
            json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("\n===== 多轮汇总 =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"报告已写入 {MULTITURN_REPORT}")
    finally:
        llm_logger.removeHandler(counter)
        cleanup_fixture_docs(retriever, created)


def main() -> None:
    parser = argparse.ArgumentParser(description="docqa 评估")
    parser.add_argument("--multiturn", action="store_true", help="运行多轮对话改写评估集")
    parser.add_argument("--repeat", type=int, default=1, help="单轮每题采样次数（>1 统计通过率与均值）")
    args = parser.parse_args()
    setup_logging()
    retriever = Retriever()
    if args.multiturn:
        run_multiturn(retriever)
    else:
        if args.repeat < 1:
            parser.error("--repeat 必须 >= 1")
        run_single(retriever, repeat=args.repeat)


if __name__ == "__main__":
    main()
