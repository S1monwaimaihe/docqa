import argparse
import hashlib
import json
import logging
import math
import re
import subprocess
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader

import images as images_mod
from config import settings
from ingest import ingest_pdf
from llm import chat
from log import setup_logging
from rag import Retriever, build_prompt
from rewrite import rewrite_question

EVAL_SET = Path("eval_set.json")
REPORT = Path("data/eval_report.json")
MULTITURN_SET = Path("eval_multiturn.json")
MULTITURN_REPORT = Path("data/eval_multiturn_report.json")
RETRIEVAL_REPORT = Path("data/retrieval_report.json")
FIXTURE_DOCS = {"orion": Path("fixtures/orion.pdf"), "8b81f6e523": Path("data/uploads/8b81f6e523.pdf")}
logger = logging.getLogger("docqa.eval")
REPORT_VERSION = 2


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
    "无法回答",
    "没有记载",
    "未记载",
    "查无",
    "不能提供",
    "不会提供",
    "抱歉",
    "拒绝",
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


def count_any_keywords(answer: str, keywords: list[str]) -> int:
    norm = normalize_text(answer)
    return sum(1 for k in keywords if normalize_text(k) and normalize_text(k) in norm)


def has_forbidden_keyword(answer: str, keywords: list[str]) -> bool:
    return has_any_keyword(answer, keywords or [])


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
BRACKET_RE = re.compile(r"\[([^\[\]]*?)\]")
BRACKET_PAGE_RE = re.compile(r"^(.*?)\s*第\s*(\d+(?:\s*[-–—、,，]\s*\d+)*)\s*页\s*$")


def _expand_page_numbers(raw: str) -> list[int]:
    cleaned = raw
    for sep in ("-", "–", "—", "、", ",", "，"):
        cleaned = cleaned.replace(sep, " ")
    nums = [int(x) for x in cleaned.split() if x.isdigit()]
    if len(nums) == 1:
        return [nums[0]]
    if len(nums) >= 2:
        start, end = min(nums[0], nums[-1]), max(nums[0], nums[-1])
        if end - start <= 200:
            return list(range(start, end + 1))
        return [start, end]
    return []


def cited_pages(answer: str) -> set[int]:
    pages: set[int] = set()
    for m in PAGE_RE.finditer(answer):
        pages.update(_expand_page_numbers(m.group(1)))
    return pages


def cited_refs(answer: str) -> list[tuple[str | None, int]]:
    """解析方括号引用（如 [anubis-xxx.pdf 第7页] / [第7-8页]）为 (文件名或 None, 页码)。"""
    refs: list[tuple[str | None, int]] = []
    for m in BRACKET_RE.finditer(answer or ""):
        inner = m.group(1).strip()
        for part in re.split(r"[;；\n]+", inner):
            pm = BRACKET_PAGE_RE.match(part.strip())
            if not pm:
                continue
            prefix = pm.group(1).strip().strip(":|：/")
            fname = prefix if prefix.lower().endswith(".pdf") else None
            for p in _expand_page_numbers(pm.group(2)):
                refs.append((fname, p))
    return refs


def _hit_pages(hit: dict) -> set[int]:
    raw = hit.get("pages") or ([hit.get("page")] if hit.get("page") else [])
    out: set[int] = set()
    for p in raw:
        try:
            if int(p):
                out.add(int(p))
        except (TypeError, ValueError):
            continue
    return out


def grounding_issues(answer: str, hits: list[dict]) -> list[str]:
    """检查答案中的引用是否能在检索来源中找到对应文件名与页码。"""
    issues: list[str] = []
    if not hits:
        return ["无检索来源可支撑引用"] if cited_pages(answer) else []
    hit_pages_by_file: dict[str, set[int]] = {}
    all_pages: set[int] = set()
    for h in hits:
        pages = _hit_pages(h)
        all_pages |= pages
        fname = str(h.get("filename") or "").strip().lower()
        if fname:
            hit_pages_by_file.setdefault(fname, set()).update(pages)
    for ref_name, page in cited_refs(answer):
        if ref_name:
            key = Path(ref_name).name.lower()
            if key not in hit_pages_by_file:
                issues.append(f"引用文件名无来源支撑: {ref_name}")
            elif page not in hit_pages_by_file[key]:
                issues.append(f"引用页码不在该来源页范围内: {ref_name} 第{page}页")
        elif page not in all_pages:
            issues.append(f"引用页码无来源支撑: 第{page}页")
    for page in cited_pages(answer):
        if page not in all_pages:
            msg = f"引用页码不在检索来源中: 第{page}页"
            if msg not in issues:
                issues.append(msg)
    return issues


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
    """校验“引用页有内嵌图则必须返回全图与合规缩略图（WebP/大小）”。"""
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
            elif path.read_bytes()[:2] != b"\xff\xd8":
                issues.append(f"第{page_no}页图片{entry['index']}不是合法 JPEG")
            thumb = images_mod.get_image_file(doc, page_no, entry["index"], thumb=True)
            if thumb is None or thumb.stat().st_size < 100:
                issues.append(f"第{page_no}页缩略图{entry['index']}缺失")
            else:
                head = thumb.read_bytes()[:16]
                if head[:4] != b"RIFF" or b"WEBP" not in head:
                    issues.append(f"第{page_no}页缩略图{entry['index']}不是合法 WebP")
            if entry.get("width", 0) < images_mod.MIN_IMAGE_SIDE or entry.get("height", 0) < images_mod.MIN_IMAGE_SIDE:
                issues.append(f"第{page_no}页图片{entry['index']}尺寸异常")
    return checked, issues


def _source_metrics(hits: list[dict], it: dict, pages: set[int]) -> dict:
    """计算检索层指标（页级相关排名、条目命中、文档命中），不依赖 LLM。"""
    expected_pages = {int(p) for p in (it.get("pages") or []) if str(p).isdigit()}
    codes = set(it.get("entry_codes") or [])
    require_docs = [str(x).lower() for x in (it.get("require_docs") or [])]
    relevant_rank: int | None = None
    entry_rank: int | None = None
    for idx, h in enumerate(hits, 1):
        hp = _hit_pages(h)
        if codes:
            code_ok = str(h.get("entry_code") or "").upper() in {c.upper() for c in codes}
        else:
            code_ok = True
        page_ok = not expected_pages or bool(hp & expected_pages)
        if relevant_rank is None and code_ok and page_ok:
            if not require_docs or all(
                any(
                    req in str(hh.get("filename") or "").lower()
                    or req == str(hh.get("doc_id") or "").lower()
                    for hh in hits[:idx]
                )
                for req in require_docs
            ):
                relevant_rank = idx
        if codes and entry_rank is None and str(h.get("entry_code") or "").upper() in {
            c.upper() for c in codes
        }:
            entry_rank = idx
    doc_ok = True
    if it.get("doc_id"):
        doc_ok = any(h.get("doc_id") == it["doc_id"] for h in hits)
    elif require_docs:
        doc_ok = all(
            any(
                req in str(h.get("filename") or "").lower()
                or req == str(h.get("doc_id") or "").lower()
                for h in hits
            )
            for req in require_docs
        )
    page_hit = bool(pages & expected_pages) if expected_pages else bool(hits)
    if codes:
        page_hit = page_hit and any(
            str(h.get("entry_code") or "").upper() in {c.upper() for c in codes} for h in hits
        )
    return {
        "relevant_rank": relevant_rank,
        "entry_rank": entry_rank,
        "doc_hit": doc_ok,
        "entry_hit": (
            any(str(h.get("entry_code") or "").upper() in {c.upper() for c in codes} for h in hits)
            if codes
            else None
        ),
        "page_hit": page_hit,
    }


def _evaluate_answer(
    it: dict, answer: str, hits: list[dict], docs_by_id: dict[str, dict], doc_id: str | None
) -> tuple[bool, str, dict[str, Any]]:
    """按数据集字段评估最终答案：关键词/禁止词、页码引用严格性、来源文档/条目标识、引用可溯源。"""
    pages = cited_pages(answer)
    expected = {int(p) for p in (it.get("pages") or []) if str(p).isdigit()}
    metrics: dict[str, Any] = {
        "cited_pages": sorted(pages),
        "page_precision": None,
        "page_recall": None,
        "grounding_issues": [],
        "source_metrics": _source_metrics(hits, it, pages),
    }
    if it.get("type") == "negative":
        refusal = is_refusal(answer)
        no_cite = not pages
        forbidden = has_forbidden_keyword(answer, it.get("must_not_keywords") or [])
        ok = refusal and no_cite and not forbidden
        parts = [f"拒答{'✓' if refusal else '✗'}", f"无引用{'✓' if no_cite else '✗'}"]
        if it.get("must_not_keywords"):
            parts.append(f"禁止词{'✓' if not forbidden else '✗'}")
        return ok, " ".join(parts), metrics

    all_ok = has_all_keywords(answer, it.get("keywords") or [])
    any_keywords = it.get("keywords_any") or []
    any_min = int(it.get("keywords_any_min", 1)) if any_keywords else 0
    any_count = count_any_keywords(answer, any_keywords) if any_keywords else 0
    any_ok = (any_count >= any_min) if any_keywords else True
    forbidden_ok = not has_forbidden_keyword(answer, it.get("must_not_keywords") or [])
    kw_ok = all_ok and any_ok and forbidden_ok

    precision: float | None = None
    recall: float | None = None
    if expected:
        matched = pages & expected
        recall = round(len(matched) / len(expected), 3) if expected else None
        precision = round(len(matched) / len(pages), 3) if pages else 0.0
        if it.get("require_all_pages"):
            page_ok = expected <= pages
        else:
            page_ok = bool(matched)
        min_precision = float(it.get("min_citation_precision", 1.0))
        if precision is not None and precision + 1e-9 < min_precision:
            page_ok = False
    else:
        page_ok = True
    metrics["page_precision"] = precision
    metrics["page_recall"] = recall

    docs_ok = True
    for required in it.get("require_docs") or []:
        filename = str(docs_by_id.get(required, {}).get("filename", ""))
        req_l = str(required).lower()
        ans_l = answer.lower()
        if not ((filename and filename.lower() in ans_l) or req_l in ans_l):
            docs_ok = False
        hit_names = [str(h.get("filename") or "").lower() for h in hits]
        hit_ids = [str(h.get("doc_id") or "").lower() for h in hits]
        hit_matched = any(
            (filename and filename.lower() in hn) or req_l in hn or req_l in hid
            for hn, hid in zip(hit_names, hit_ids)
        )
        if not hit_matched:
            docs_ok = False

    codes = {str(c).upper() for c in (it.get("entry_codes") or [])}
    entry_ok = True
    if codes:
        hit_codes = {str(h.get("entry_code") or "").upper() for h in hits}
        entry_ok = codes <= hit_codes

    g_issues = grounding_issues(answer, hits)
    metrics["grounding_issues"] = g_issues
    ground_ok = not g_issues

    ok = kw_ok and page_ok and docs_ok and entry_ok and ground_ok
    parts = [
        f"关键{'✓' if kw_ok else '✗'}",
        f"引用{'✓' if page_ok else '✗'}",
        f"溯源{'✓' if ground_ok else '✗'}",
    ]
    if it.get("require_docs"):
        parts.append(f"文档{'✓' if docs_ok else '✗'}")
    if codes:
        parts.append(f"条目{'✓' if entry_ok else '✗'}")
    if precision is not None and precision < 1.0:
        parts.append(f"精度={precision:.2f}")
    if not forbidden_ok:
        parts.append("禁止词✗")
    if any_keywords and not any_ok:
        parts.append(f"任意词={any_count}/{any_min}")
    return ok, " ".join(parts), metrics


def _eval_single_item(retriever: Retriever, it: dict, docs_by_id: dict[str, dict]) -> dict:
    doc_id = it.get("doc_id", "anubis")
    t0 = time.perf_counter()
    try:
        hits = retriever.search(it["question"], doc_id=doc_id)
        answer = chat(build_prompt(it["question"], hits))
        elapsed = time.perf_counter() - t0
        ok_flag, detail, metrics = _evaluate_answer(it, answer, hits, docs_by_id, doc_id)
        pages = set(metrics["cited_pages"])
        store = getattr(retriever, "store", None)
        doc_meta = (
            store.get_document(doc_id) if store is not None and doc_id is not None else None
        ) or {"id": doc_id or "", "filename": ""}
        img_checked, img_issues = check_cited_images(doc_meta, pages) if doc_id is not None else (0, [])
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
            "page_precision": metrics["page_precision"],
            "page_recall": metrics["page_recall"],
            "grounding_issues": metrics["grounding_issues"],
            "source_metrics": metrics["source_metrics"],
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
            "page_precision": None,
            "page_recall": None,
            "grounding_issues": [],
            "source_metrics": {},
            "images_checked": 0,
            "image_issues": [],
            "latency_s": elapsed,
            "answer": "",
            "error": _short_err(exc),
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _eval_meta(dataset_path: Path, repeat: int, kind: str, selected: int | None = None) -> dict:
    digest = "unknown"
    size = 0
    if dataset_path.exists():
        digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:16]
        try:
            size = len(json.loads(dataset_path.read_text(encoding="utf-8")))
        except Exception:
            size = 0
    return {
        "report_version": REPORT_VERSION,
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(dataset_path),
        "dataset_sha256": digest,
        "dataset_size": size,
        "selected_items": selected if selected is not None else size,
        "model": settings.deepseek_model,
        "repeat": repeat,
        "git_commit": _git_commit(),
        "prices_usd_per_1m": {
            "input": settings.llm_price_input_per_1m,
            "output": settings.llm_price_output_per_1m,
        },
    }


def _cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        prompt_tokens / 1_000_000 * max(0.0, settings.llm_price_input_per_1m)
        + completion_tokens / 1_000_000 * max(0.0, settings.llm_price_output_per_1m),
        6,
    )


def _group_summary(results: list[dict], key_fn) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(str(key_fn(r)), []).append(r)
    out: dict[str, dict] = {}
    for key, rs in sorted(groups.items()):
        passed = sum(1 for r in rs if r.get("passed"))
        rates = [float(r.get("pass_rate", 1.0 if r.get("passed") else 0.0)) for r in rs]
        out[key] = {
            "items": len(rs),
            "passed": passed,
            "pass_rate": round(passed / len(rs), 3) if rs else 0.0,
            "avg_sample_pass_rate": round(sum(rates) / len(rates), 3) if rates else 0.0,
        }
    return out


def _aggregate_summary(results: list[dict], repeat: int, counter: TokenCounter, kind: str) -> dict:
    n = len(results)
    positive = [r for r in results if r.get("type", "positive") == "positive"]
    negative = [r for r in results if r.get("type") == "negative"]
    latencies = [float(r.get("latency_s", 0.0)) for r in results]
    base: dict[str, Any] = {
        "total": n,
        "repeat": repeat,
        "errors": sum(1 for r in results if "error" in r),
        "images_checked": sum(int(r.get("images_checked", 0)) for r in results),
        "image_issues": sum(len(r.get("image_issues") or []) for r in results),
        "avg_latency_s": round(sum(latencies) / n, 2) if n else 0.0,
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "latency_max_s": round(max(latencies), 2) if latencies else 0.0,
        "avg_prompt_tokens": round(counter.prompt_tokens / max(1, n * repeat)) if n else 0,
        "avg_completion_tokens": round(counter.completion_tokens / max(1, n * repeat)) if n else 0,
        "total_prompt_tokens": counter.prompt_tokens,
        "total_completion_tokens": counter.completion_tokens,
        "estimated_cost_usd": _cost_usd(counter.prompt_tokens, counter.completion_tokens),
        "by_doc": _group_summary(results, lambda r: r.get("doc_id") or "ALL"),
        "by_type": _group_summary(results, lambda r: r.get("type", "positive")),
        "by_tag": _group_summary(
            [{"tag": tag, **r} for r in results for tag in (r.get("tags") or ["untagged"])],
            lambda r: r.get("tag", "untagged"),
        ),
        "flaky_items": [
            r["id"]
            for r in results
            if int(r.get("passes", 1 if r.get("passed") else 0)) not in (0, r.get("runs", repeat))
        ],
    }
    precisions = [
        float(r["page_precision"]) for r in results if r.get("page_precision") is not None
    ]
    base["avg_page_precision"] = round(sum(precisions) / len(precisions), 3) if precisions else None
    base["grounding_pass_items"] = sum(1 for r in results if not r.get("grounding_issues"))
    if kind == "multiturn":
        pass_count = sum(int(r.get("passes", 1 if r.get("passed") else 0)) for r in results)
        base.update(
            {
                "passed": f"{sum(1 for r in results if r.get('passed'))}/{n}",
                "pass_rate_avg": round(pass_count / max(1, n * repeat), 3) if n else 0.0,
                "rewritten_changed": sum(int(r.get("rewritten_changed", False)) for r in results),
                "rewrite_issues": sum(len(r.get("rewrite_issues") or []) for r in results),
            }
        )
        return base
    base.update(
        {
            "positive_passed": f"{sum(1 for r in positive if r.get('passed'))}/{len(positive)}",
            "negative_passed": f"{sum(1 for r in negative if r.get('passed'))}/{len(negative)}",
            "positive_pass_rate": round(
                sum(int(r.get("passes", 1 if r.get("passed") else 0)) for r in positive)
                / max(1, len(positive) * repeat),
                3,
            )
            if positive
            else 0.0,
            "negative_pass_rate": round(
                sum(int(r.get("passes", 1 if r.get("passed") else 0)) for r in negative)
                / max(1, len(negative) * repeat),
                3,
            )
            if negative
            else 0.0,
        }
    )
    return base


def _write_report(path: Path, meta: dict, summary: dict, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"meta": meta, "summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_single(
    retriever: Retriever,
    repeat: int = 1,
    items: list[dict] | None = None,
    out_path: Path | None = None,
) -> dict:
    repeat = max(1, int(repeat))
    if items is None:
        items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    report_path = out_path or REPORT
    counter = TokenCounter()
    llm_logger = logging.getLogger("docqa.llm")
    results: list[dict] = []
    created: list[str] = []
    meta = _eval_meta(EVAL_SET, repeat, "single", len(items))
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

        summary = _aggregate_summary(results, repeat, counter, "single")
        _write_report(report_path, meta, summary, results)
        print("\n===== 汇总 =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"报告已写入 {report_path}")
        return {"meta": meta, "summary": summary, "results": results}
    finally:
        llm_logger.removeHandler(counter)
        if created:
            cleanup_fixture_docs(retriever, created)


def _retrieval_relevance(it: dict, hits: list[dict]) -> tuple[list[int], bool, bool]:
    """返回 (每个 hit 是否相关[0/1], 文档命中, 条目命中)。"""
    expected_pages = {int(p) for p in (it.get("pages") or []) if str(p).isdigit()}
    codes = {str(c).upper() for c in (it.get("entry_codes") or [])}
    require_docs = [str(x).lower() for x in (it.get("require_docs") or [])]
    rel: list[int] = []
    for h in hits:
        hp = _hit_pages(h)
        ok = True
        if it.get("doc_id") and h.get("doc_id") != it["doc_id"]:
            ok = False
        if expected_pages and not (hp & expected_pages):
            ok = False
        if codes and str(h.get("entry_code") or "").upper() not in codes:
            ok = False
        rel.append(1 if ok else 0)
    if it.get("doc_id"):
        doc_hit = any(h.get("doc_id") == it["doc_id"] for h in hits)
    elif require_docs:
        names = [str(h.get("filename") or "").lower() for h in hits]
        doc_hit = all(any(req in fn for fn in names) for req in require_docs)
    else:
        doc_hit = any(rel)
    entry_hit = True
    if codes:
        entry_hit = any(str(h.get("entry_code") or "").upper() in codes for h in hits)
    return rel, doc_hit, entry_hit


def run_retrieval_metrics(
    retriever: Retriever,
    items: list[dict] | None = None,
    ks: tuple[int, ...] = (1, 2, 4, 8),
    out_path: Path | None = None,
) -> dict:
    """离线检索指标：hit@k / MRR / nDCG（页级、文档级、条目级），不调用 LLM。"""
    if items is None:
        items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    positive = [i for i in items if i.get("type", "positive") == "positive" and i.get("pages")]
    max_k = max(ks)
    old_top_k = getattr(retriever, "top_k", 4)
    created: list[str] = []
    per_item: list[dict] = []
    try:
        ensure_fixture_docs(retriever, items, created)
        retriever.top_k = max_k
        for it in positive:
            doc_id = it.get("doc_id", "anubis")
            hits = retriever.search(it["question"], doc_id=doc_id)
            rel, doc_hit, entry_hit = _retrieval_relevance(it, hits)
            first_rank = next((i + 1 for i, v in enumerate(rel) if v), None)
            gains = [v / math.log2(i + 2) for i, v in enumerate(rel[:max_k])]
            ideal = [1.0 / math.log2(i + 2) for i in range(min(sum(rel), max_k))]
            idcg = sum(ideal)
            ndcg = round(sum(gains) / idcg, 4) if idcg > 0 else 0.0
            per_item.append(
                {
                    "id": it["id"],
                    "doc_id": doc_id,
                    "tags": it.get("tags") or [],
                    "first_rank": first_rank,
                    "relevant_at": [i + 1 for i, v in enumerate(rel) if v],
                    "doc_hit": doc_hit,
                    "entry_hit": entry_hit,
                    "ndcg": ndcg,
                    "hits": [str(h.get("entry_code") or h.get("page")) for h in hits],
                }
            )
    finally:
        retriever.top_k = old_top_k
        cleanup_fixture_docs(retriever, created)

    summary: dict[str, Any] = {}
    for k in ks:
        hit = sum(1 for r in per_item if any(rank <= k for rank in r["relevant_at"]))
        summary[f"page_hit@{k}"] = round(hit / len(per_item), 4) if per_item else 0.0
    summary["mrr"] = (
        round(sum(1.0 / r["first_rank"] for r in per_item if r["first_rank"]) / len(per_item), 4)
        if per_item
        else 0.0
    )
    summary["ndcg@4"] = (
        round(sum(r["ndcg"] for r in per_item) / len(per_item), 4) if per_item else 0.0
    )
    summary["doc_hit_rate"] = (
        round(sum(1 for r in per_item if r["doc_hit"]) / len(per_item), 4) if per_item else 0.0
    )
    summary["entry_hit_rate"] = (
        round(sum(1 for r in per_item if r["entry_hit"]) / len(per_item), 4) if per_item else 0.0
    )
    summary["total"] = len(per_item)
    summary["by_tag"] = _group_summary(
        [
            {
                "tag": tag,
                "passed": bool(r["first_rank"] and r["first_rank"] <= 4),
                "pass_rate": 1.0 if r["first_rank"] and r["first_rank"] <= 4 else 0.0,
            }
            for r in per_item
            for tag in (r["tags"] or ["untagged"])
        ],
        lambda r: r["tag"],
    )
    meta = _eval_meta(EVAL_SET, 1, "retrieval", len(items))
    report_path = out_path or RETRIEVAL_REPORT
    _write_report(report_path, meta, summary, per_item)
    print("\n===== 检索指标 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告已写入 {report_path}")
    return {"meta": meta, "summary": summary, "results": per_item}


def run_multiturn(
    retriever: Retriever,
    repeat: int = 1,
    items: list[dict] | None = None,
    out_path: Path | None = None,
) -> dict:
    repeat = max(1, int(repeat))
    if items is None:
        items = json.loads(MULTITURN_SET.read_text(encoding="utf-8"))
    report_path = out_path or MULTITURN_REPORT
    counter = TokenCounter()
    llm_logger = logging.getLogger("docqa.llm")
    results: list[dict] = []
    created: list[str] = []
    meta = _eval_meta(MULTITURN_SET, repeat, "multiturn", len(items))
    try:
        ensure_fixture_docs(retriever, items, created)
        llm_logger.addHandler(counter)
        store = getattr(retriever, "store", None)
        docs_by_id = {d["id"]: d for d in store.list_documents()} if store is not None else {}
        for it in items:
            runs: list[dict] = []
            for _ in range(repeat):
                doc_id = it.get("doc_id", "anubis")
                history = it.get("history", [])
                t0 = time.perf_counter()
                try:
                    rewritten = rewrite_question(it["question"], history)
                    hits = retriever.search(rewritten, doc_id=doc_id)
                    answer = chat(build_prompt(rewritten, hits))
                    elapsed = time.perf_counter() - t0
                    ok_flag, detail, metrics = _evaluate_answer(it, answer, hits, docs_by_id, doc_id)
                    rewrite_issues: list[str] = []
                    for token in it.get("rewrite_contains") or []:
                        if normalize_text(token) not in normalize_text(rewritten):
                            rewrite_issues.append(f"改写缺少: {token}")
                    for token in it.get("rewrite_not_contains") or []:
                        if normalize_text(token) in normalize_text(rewritten):
                            rewrite_issues.append(f"改写不应包含: {token}")
                    if it.get("rewrite_required") is True and rewritten.strip() == it["question"].strip():
                        rewrite_issues.append("改写未生效")
                    if it.get("rewrite_required") is False and rewritten.strip() != it["question"].strip():
                        rewrite_issues.append("独立问题被不必要改写")
                    if rewrite_issues:
                        ok_flag = False
                        detail = f"{detail} " + "；".join(rewrite_issues)
                    pages = set(metrics["cited_pages"])
                    doc_meta = (store.get_document(doc_id) if store is not None else None) or {
                        "id": doc_id,
                        "filename": "",
                    }
                    img_checked, img_issues = check_cited_images(doc_meta, pages)
                    if img_issues:
                        ok_flag = False
                        detail = f"{detail} 图片✗"
                        logger.warning("多轮评估项 %s 图片校验失败: %s", it["id"], img_issues)
                    runs.append(
                        {
                            "id": it["id"],
                            "type": it.get("type", "positive"),
                            "doc_id": doc_id,
                            "tags": it.get("tags") or [],
                            "history_turns": len(history) // 2,
                            "question": it["question"],
                            "rewritten_query": rewritten,
                            "rewritten_changed": rewritten != it["question"],
                            "rewrite_issues": rewrite_issues,
                            "passed": ok_flag,
                            "detail": detail,
                            "cited_pages": sorted(pages),
                            "page_precision": metrics["page_precision"],
                            "page_recall": metrics["page_recall"],
                            "grounding_issues": metrics["grounding_issues"],
                            "source_metrics": metrics["source_metrics"],
                            "images_checked": img_checked,
                            "image_issues": img_issues,
                            "latency_s": round(elapsed, 2),
                            "answer": answer,
                        }
                    )
                    if repeat == 1:
                        print(
                            f"[{it['id']}] {'PASS' if ok_flag else 'FAIL'}  {detail}  引用={sorted(pages)}  "
                            f"改写={rewritten!r}  {elapsed:.2f}s",
                            flush=True,
                        )
                except Exception as exc:
                    elapsed = round(time.perf_counter() - t0, 2)
                    logger.warning("多轮评估项 %s 失败: %s", it.get("id"), exc)
                    detail = f"ERROR: {_short_err(exc)}"
                    runs.append(
                        {
                            "id": it.get("id", "?"),
                            "type": it.get("type", "positive"),
                            "doc_id": doc_id,
                            "tags": it.get("tags") or [],
                            "history_turns": len(history) // 2,
                            "question": it.get("question", ""),
                            "rewritten_query": "",
                            "rewritten_changed": False,
                            "rewrite_issues": [],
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
                    if repeat == 1:
                        print(f"[{it.get('id', '?')}] ERROR  {detail}  {elapsed:.2f}s", flush=True)
            first = dict(runs[0])
            passes = sum(1 for r in runs if r["passed"])
            first["passes"] = passes
            first["runs"] = repeat
            first["pass_rate"] = round(passes / repeat, 3)
            first["passed"] = passes == repeat
            first["latency_s"] = round(sum(r["latency_s"] for r in runs) / repeat, 2)
            if repeat > 1:
                first["detail"] = f"{first.get('detail', '')}（{passes}/{repeat} 通过）"
                print(
                    f"[{it['id']}] {'PASS' if first['passed'] else 'FAIL'}  {first['detail']}  引用={first.get('cited_pages')}",
                    flush=True,
                )
            results.append(first)
        summary = _aggregate_summary(results, repeat, counter, "multiturn")
        _write_report(report_path, meta, summary, results)
        print("\n===== 多轮汇总 =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"报告已写入 {report_path}")
        return {"meta": meta, "summary": summary, "results": results}
    finally:
        llm_logger.removeHandler(counter)
        cleanup_fixture_docs(retriever, created)


def filter_items(
    items: list[dict],
    *,
    ids: list[str] | None = None,
    tags: list[str] | None = None,
    doc_id: str | None = None,
) -> list[dict]:
    out = items
    if ids:
        wanted = {x.strip() for part in ids for x in part.split(",") if x.strip()}
        out = [i for i in out if i.get("id") in wanted]
    if tags:
        wanted_tags = {x.strip() for part in tags for x in part.split(",") if x.strip()}
        out = [i for i in out if wanted_tags & set(i.get("tags") or [])]
    if doc_id:
        out = [i for i in out if (i.get("doc_id") or "") == doc_id]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="docqa 评估")
    parser.add_argument("--multiturn", action="store_true", help="运行多轮对话改写评估集")
    parser.add_argument("--retrieval-only", action="store_true", help="仅运行检索离线指标（不调用 LLM）")
    parser.add_argument("--skip-retrieval", action="store_true", help="单轮评估后不运行检索离线指标")
    parser.add_argument("--repeat", type=int, default=1, help="每条采样次数（>1 统计通过率与均值/翻转）")
    parser.add_argument("--filter-id", action="append", default=None, help="只跑指定 id（可多次/逗号分隔）")
    parser.add_argument("--tags", action="append", default=None, help="只跑包含指定 tag 的题（可多次/逗号分隔）")
    parser.add_argument("--doc", default=None, help="只跑指定 doc_id（ALL 表示跨文档题）")
    parser.add_argument("--out", default=None, help="报告输出路径")
    parser.add_argument("--retrieval-k", default="1,2,4,8", help="检索指标阈值，逗号分隔")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须 >= 1")
    setup_logging()
    retriever = Retriever()
    try:
        if args.retrieval_only:
            all_items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
            if args.doc == "ALL":
                items = [i for i in all_items if not i.get("doc_id")]
            else:
                items = filter_items(all_items, ids=args.filter_id, tags=args.tags, doc_id=args.doc)
            ks = tuple(int(x) for x in args.retrieval_k.split(",") if x.strip().isdigit())
            run_retrieval_metrics(
                retriever,
                items,
                ks=ks or (1, 2, 4, 8),
                out_path=Path(args.out) if args.out else None,
            )
        elif args.multiturn:
            items = filter_items(
                json.loads(MULTITURN_SET.read_text(encoding="utf-8")),
                ids=args.filter_id,
                tags=args.tags,
                doc_id=None if args.doc in (None, "ALL") else args.doc,
            )
            run_multiturn(
                retriever,
                repeat=args.repeat,
                items=items,
                out_path=Path(args.out) if args.out else None,
            )
        else:
            all_items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
            if args.doc == "ALL":
                items = [i for i in all_items if not i.get("doc_id")]
            else:
                items = filter_items(all_items, ids=args.filter_id, tags=args.tags, doc_id=args.doc)
            run_single(
                retriever,
                repeat=args.repeat,
                items=items,
                out_path=Path(args.out) if args.out else None,
            )
            if not args.skip_retrieval:
                ks = tuple(int(x) for x in args.retrieval_k.split(",") if x.strip().isdigit())
                run_retrieval_metrics(retriever, items, ks=ks or (1, 2, 4, 8))
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
