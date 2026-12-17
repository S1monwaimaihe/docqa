import json
import logging
import re
import time
from pathlib import Path

from ingest import ingest_pdf
from llm import chat
from log import setup_logging
from rag import Retriever, build_prompt

EVAL_SET = Path("eval_set.json")
REPORT = Path("data/eval_report.json")
FIXTURE_DOCS = {"orion": Path("fixtures/orion.pdf")}


def ensure_fixture_docs(retriever: Retriever, items: list[dict]) -> None:
    needed = {it.get("doc_id", "anubis") for it in items}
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
            changed = True
    if changed:
        retriever.refresh()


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


def main() -> None:
    setup_logging()
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    retriever = Retriever()
    ensure_fixture_docs(retriever, items)
    counter = TokenCounter()
    logging.getLogger("docqa.llm").addHandler(counter)

    results = []
    for it in items:
        doc_id = it.get("doc_id", "anubis")
        t0 = time.perf_counter()
        hits = retriever.search(it["question"], doc_id=doc_id)
        answer = chat(build_prompt(it["question"], hits))
        elapsed = time.perf_counter() - t0
        pages = cited_pages(answer)

        if it["type"] == "negative":
            ok_flag = any(k in answer for k in ("没有提到", "未提到", "未提及"))
            detail = "拒答" if ok_flag else "疑似编造"
        else:
            answer_l = answer.lower()
            kw_ok = all(k.lower() in answer_l for k in it.get("keywords", []))
            any_keywords = it.get("keywords_any", [])
            if any_keywords:
                kw_ok = kw_ok and any(k.lower() in answer_l for k in any_keywords)
            cite_ok = bool(pages & set(it.get("pages", [])))
            ok_flag = kw_ok and cite_ok
            detail = f"关键{'✓' if kw_ok else '✗'} 引用{'✓' if cite_ok else '✗'}"

        results.append({"id": it["id"], "type": it["type"], "doc_id": doc_id, "question": it["question"],
                        "passed": ok_flag, "detail": detail, "cited_pages": sorted(pages),
                        "latency_s": round(elapsed, 2), "answer": answer})
        print(f"[{it['id']}] {'PASS' if ok_flag else 'FAIL'}  {detail}  引用={sorted(pages)}  {elapsed:.2f}s", flush=True)

    pos = [r for r in results if r["type"] == "positive"]
    neg = [r for r in results if r["type"] == "negative"]
    summary = {
        "total": len(results),
        "positive_passed": f"{sum(r['passed'] for r in pos)}/{len(pos)}",
        "negative_passed": f"{sum(r['passed'] for r in neg)}/{len(neg)}",
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / len(results), 2),
        "avg_prompt_tokens": round(counter.prompt_tokens / len(results)),
        "avg_completion_tokens": round(counter.completion_tokens / len(results)),
        "total_prompt_tokens": counter.prompt_tokens,
        "total_completion_tokens": counter.completion_tokens,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== 汇总 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告已写入 {REPORT}")


if __name__ == "__main__":
    main()