"""上下文 token 成本对比：全库 / 整本文档 / top-k 检索块 / 仅摘录 / 当前 Prompt。

使用本地 embedding tokenizer 作为统一计量代理（同一 tokenizer 下相对比例可靠），
按配置的每百万输入 token 单价估算成本。输出 data/token_cost_report.json。

用法（需要 QDRANT_URL 与 DOCQA_REGISTRY）：
  uv run python scripts/analyze_tokens.py --dataset eval_set.json --out data/token_cost_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag import Retriever, build_prompt  # noqa: E402


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    return round(float(ordered[f] + (ordered[c] - ordered[f]) * (k - f)), 1)


def token_stats(values: list[int], input_price_per_1m: float = 0.27) -> dict[str, Any]:
    if not values:
        return {"queries": 0, "avg": 0.0, "median": 0.0, "p95": 0.0, "max": 0}
    avg = sum(values) / len(values)
    return {
        "queries": len(values),
        "avg": round(avg, 1),
        "median": round(float(sorted(values)[len(values) // 2]), 1),
        "p95": percentile(values, 95),
        "max": int(max(values)),
        "cost_usd_per_query": round(avg / 1_000_000 * input_price_per_1m, 6),
        "cost_usd_per_10k_queries": round(avg * 10000 / 1_000_000 * input_price_per_1m, 4),
    }


def run_analysis(dataset: Path, input_price_per_1m: float = 0.27) -> dict[str, Any]:
    items = json.loads(dataset.read_text(encoding="utf-8"))
    positives = [it for it in items if it.get("type", "positive") == "positive" and it.get("pages")]
    retriever = Retriever()
    tokenizer = retriever.model.tokenizer  # type: ignore[attr-defined]

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    old_top_k = retriever.top_k
    retriever.top_k = 8
    strategies: dict[str, list[int]] = {
        "full_library": [],
        "target_doc_pages": [],
        "top8_pages_full": [],
        "top4_pages_full": [],
        "top2_pages_full": [],
        "top4_excerpt_only": [],
    }
    try:
        pages_by_doc: dict[str, list[str]] = {}
        for chunk in retriever.chunks:
            if chunk.get("kind") == "entry":
                continue
            pages_by_doc.setdefault(chunk.get("doc_id", ""), []).append(chunk.get("text", ""))
        library_text = "\n\n".join(
            text for doc_id in sorted(pages_by_doc) for text in pages_by_doc[doc_id]
        )
        # Prompt 模板与问题本身的基准 token（用空上下文近似：build_prompt(question, [])）
        for it in positives:
            question = it["question"]
            doc_id = it.get("doc_id") or ""
            hits = retriever.search(question, doc_id=doc_id or None)
            base_prompt = build_prompt(question, [])
            template_tokens = count(base_prompt)
            strategies["full_library"].append(template_tokens + count(library_text))
            doc_text = "\n\n".join(pages_by_doc.get(doc_id, [])) if doc_id else library_text
            strategies["target_doc_pages"].append(template_tokens + count(doc_text))
            for name, k in (("top8_pages_full", 8), ("top4_pages_full", 4), ("top2_pages_full", 2)):
                strategies[name].append(count(build_prompt(question, hits[:k])))
            excerpt_hits = [
                {**h, "text": h.get("excerpt") or h.get("text", "")} for h in hits[:4]
            ]
            strategies["top4_excerpt_only"].append(count(build_prompt(question, excerpt_hits)))
    finally:
        retriever.top_k = old_top_k
        close = getattr(retriever, "close", None)
        if callable(close):
            close()

    stats = {name: token_stats(values, input_price_per_1m) for name, values in strategies.items()}
    baseline_full = stats["full_library"]["avg"]
    baseline_doc = stats["target_doc_pages"]["avg"]
    reduction = {}
    for name in ("target_doc_pages", "top8_pages_full", "top4_pages_full", "top2_pages_full", "top4_excerpt_only"):
        avg = stats[name]["avg"]
        reduction[name] = {
            "vs_full_library_pct": round((1 - avg / baseline_full) * 100, 2) if baseline_full else 0.0,
            "vs_target_doc_pct": round((1 - avg / baseline_doc) * 100, 2) if baseline_doc else 0.0,
        }
    return {
        "dataset": str(dataset),
        "positive_questions": len(positives),
        "tokenizer": "BAAI/bge-small-zh-v1.5 tokenizer（统一计量代理）",
        "input_price_usd_per_1m": input_price_per_1m,
        "strategies": stats,
        "reduction": reduction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="上下文 token 成本对比")
    parser.add_argument("--dataset", default="eval_set.json")
    parser.add_argument("--input-price-per-1m", type=float, default=0.27)
    parser.add_argument("--out", default="data/token_cost_report.json")
    args = parser.parse_args()
    report = run_analysis(Path(args.dataset), args.input_price_per_1m)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
