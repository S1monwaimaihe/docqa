"""低置信度 CrossEncoder 阈值调优实验。

对评估集抽样 + 完整 holdout 正例计算：
- 融合排序（向量+BM25 RRF）基线
- CrossEncoder 精排后的排序
- 不同低置信度阈值/边距下「按需精排」的 hit@1 / MRR / nDCG@4 / 触发率 / 平均打分对数

用法（需要 QDRANT_URL 与 DOCQA_REGISTRY 指向已入库环境）：
  uv run python scripts/tune_reranker.py --eval-sample 40 --out data/rerank_tuning.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import try_to_load_from_cache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from constants import RERANK_MODEL  # noqa: E402
from rag import Retriever  # noqa: E402

HOLDOUT = Path("eval_holdout.json")
EVAL_SET = Path("eval_set.json")


def _hit_pages(hit: dict) -> set[int]:
    raw = hit.get("pages") or ([hit.get("page")] if hit.get("page") else [])
    return {int(p) for p in raw if str(p).isdigit() or isinstance(p, int)}


def relevance_flags(it: dict, hits: list[dict]) -> list[int]:
    expected_pages = {int(p) for p in (it.get("pages") or []) if str(p).isdigit()}
    codes = {str(c).upper() for c in (it.get("entry_codes") or [])}
    flags: list[int] = []
    for hit in hits:
        ok = True
        if it.get("doc_id") and hit.get("doc_id") != it["doc_id"]:
            ok = False
        if expected_pages and not (_hit_pages(hit) & expected_pages):
            ok = False
        if codes and str(hit.get("entry_code") or "").upper() not in codes:
            ok = False
        flags.append(1 if ok else 0)
    return flags


def ranking_metrics(flags: list[int], k: int = 4) -> dict[str, float]:
    if not flags:
        return {"hit@1": 0.0, "mrr": 0.0, "ndcg@4": 0.0}
    hit1 = 1.0 if flags[0] else 0.0
    first = next((i + 1 for i, v in enumerate(flags) if v), None)
    mrr = 1.0 / first if first else 0.0
    gains = [v / math.log2(i + 2) for i, v in enumerate(flags[:k])]
    ideal = [1.0 / math.log2(i + 2) for i in range(min(sum(flags), k))]
    idcg = sum(ideal)
    ndcg = sum(gains) / idcg if idcg > 0 else 0.0
    return {"hit@1": hit1, "mrr": mrr, "ndcg@4": ndcg}


def evaluate_policy(
    records: list[dict[str, Any]], threshold: float, margin: float, *, always: bool | None = None
) -> dict[str, Any]:
    """模拟低置信度门控：confidence < threshold 或 top1-top2 gap < margin 时触发精排。"""
    total = len(records)
    if total == 0:
        return {"items": 0, "trigger_rate": 0.0, "hit@1": 0.0, "mrr": 0.0, "ndcg@4": 0.0}
    triggered = 0
    sums = {"hit@1": 0.0, "mrr": 0.0, "ndcg@4": 0.0}
    for rec in records:
        if always is True:
            use_rerank = True
        elif always is False:
            use_rerank = False
        else:
            use_rerank = rec["confidence"] < threshold or rec["gap"] < margin
        triggered += 1 if use_rerank else 0
        flags = rec["rerank_flags"] if use_rerank else rec["fusion_flags"]
        m = ranking_metrics(flags)
        for key in sums:
            sums[key] += m[key]
    return {
        "items": total,
        "trigger_rate": round(triggered / total, 4),
        "hit@1": round(sums["hit@1"] / total, 4),
        "mrr": round(sums["mrr"] / total, 4),
        "ndcg@4": round(sums["ndcg@4"] / total, 4),
    }


def evaluate_thresholds(
    records: list[dict[str, Any]],
    thresholds: list[float],
    margin: float,
    ms_per_pair: float,
    pairs_per_query: int = 8,
) -> dict[str, Any]:
    rows = {
        "always_off": {**evaluate_policy(records, 0, 0, always=False), "avg_pairs": 0},
        "always_on": {
            **evaluate_policy(records, 0, 0, always=True),
            "avg_pairs": pairs_per_query,
        },
    }
    for t in thresholds:
        res = evaluate_policy(records, t, margin)
        triggered = res["trigger_rate"]
        avg_pairs = triggered * pairs_per_query
        rows[f"threshold={t:g},margin={margin:g}"] = {
            **res,
            "avg_pairs": round(avg_pairs, 2),
            "est_rerank_ms": round(avg_pairs * ms_per_pair, 1),
        }
    return rows


def _select_items(eval_sample: int) -> list[tuple[str, dict]]:
    eval_items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    holdout_items = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    positives = [it for it in eval_items if it.get("type", "positive") == "positive" and it.get("pages")]
    step = max(1, len(positives) // max(1, eval_sample))
    selected = [("eval", it) for it in positives[::step][:eval_sample]]
    selected += [
        ("holdout", it)
        for it in holdout_items
        if it.get("type", "positive") == "positive" and it.get("pages")
    ]
    return selected


def run_tuning(eval_sample: int = 40, pairs_per_query: int = 8) -> dict[str, Any]:
    from sentence_transformers import CrossEncoder

    retriever = Retriever()
    old_top_k = retriever.top_k
    retriever.top_k = pairs_per_query
    cached = all(
        isinstance(try_to_load_from_cache(RERANK_MODEL, f), str)
        for f in ("config.json", "model.safetensors")
    )
    reranker = CrossEncoder(RERANK_MODEL, local_files_only=cached)
    records: list[dict[str, Any]] = []
    total_pairs = 0
    rerank_seconds = 0.0
    try:
        for dataset_name, it in _select_items(eval_sample):
            hits = retriever.search(it["question"], doc_id=it.get("doc_id", "anubis"))
            if not hits:
                continue
            fusion_flags = relevance_flags(it, hits)
            vec_scores = sorted((float(h["vector_score"]) for h in hits[:2]), reverse=True)
            confidence = vec_scores[0] if vec_scores else 0.0
            gap = (vec_scores[0] - vec_scores[1]) if len(vec_scores) > 1 else confidence
            t0 = time.perf_counter()
            scores = reranker.predict([(it["question"], h.get("text", "")) for h in hits])
            elapsed = time.perf_counter() - t0
            total_pairs += len(hits)
            rerank_seconds += elapsed
            order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
            rerank_flags = [fusion_flags[i] for i in order]
            records.append(
                {
                    "id": it["id"],
                    "dataset": dataset_name,
                    "confidence": round(confidence, 4),
                    "gap": round(gap, 4),
                    "fusion_flags": fusion_flags,
                    "rerank_flags": rerank_flags,
                    "pair_ms": round(elapsed * 1000 / max(1, len(hits)), 2),
                }
            )
    finally:
        retriever.top_k = old_top_k
        close = getattr(retriever, "close", None)
        if callable(close):
            close()

    ms_per_pair = (rerank_seconds * 1000 / total_pairs) if total_pairs else 0.0
    thresholds = [0.3, 0.45, 0.55, 0.7]
    report = {
        "queries": len(records),
        "eval_queries": sum(1 for r in records if r["dataset"] == "eval"),
        "holdout_queries": sum(1 for r in records if r["dataset"] == "holdout"),
        "pairs_per_query": pairs_per_query,
        "ms_per_pair": round(ms_per_pair, 2),
        "thresholds": {
            "all": evaluate_thresholds(records, thresholds, 0.02, ms_per_pair, pairs_per_query),
            "eval_only": evaluate_thresholds(
                [r for r in records if r["dataset"] == "eval"],
                thresholds,
                0.02,
                ms_per_pair,
                pairs_per_query,
            ),
            "holdout_only": evaluate_thresholds(
                [r for r in records if r["dataset"] == "holdout"],
                thresholds,
                0.02,
                ms_per_pair,
                pairs_per_query,
            ),
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="低置信度 CrossEncoder 阈值调优")
    parser.add_argument("--eval-sample", type=int, default=40)
    parser.add_argument("--pairs-per-query", type=int, default=8)
    parser.add_argument("--out", default="data/rerank_tuning.json")
    args = parser.parse_args()
    report = run_tuning(args.eval_sample, args.pairs_per_query)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
