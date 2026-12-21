# 低置信度 CrossEncoder 阈值调优报告

> 实验脚本：`scripts/tune_reranker.py`（原始结果：`data/rerank_tuning.json`）  
> 模型：`BAAI/bge-reranker-base`（本地缓存，CPU 推理）  
> 数据：评估集正例等距抽样 40 题 + 完整 holdout 正例 13 题 = **53 题**；每题取融合排序 top-8 候选（424 个 query-passage 对）。  
> 指标：`hit@1` / `MRR` / `nDCG@4`（页级 + 条目级相关性，判定口径与 `eval.py` 一致）。

## 背景

默认 `USE_RERANKER=0`。v0.4.0 新增低置信度门控：仅当 top 向量相似度低于 `RERANK_CONFIDENCE_THRESHOLD` 或 top1/top2 差值小于 `RERANK_MARGIN_THRESHOLD` 时才调用 CrossEncoder，以降低全量精排的 CPU 延迟。本实验验证该门控阈值是否能在质量与延迟之间取得更好平衡。

## 实验开销

- 加载 CrossEncoder 约 15s（CPU）。
- 对长条目文本精排成本高：平均 **406.7 ms / query-passage 对**，即单次 8 对候选约 **3.25s**；因此“全量精排”在无 GPU 的本机环境延迟代价显著。
- 低置信度门控只对命中阈值的查询打分，未触发查询 0 额外开销。

## 结果（53 题汇总）

| 策略 | 触发率 | hit@1 | MRR | nDCG@4 | 平均打分对数 | 估算精排耗时/查询 |
|---|---:|---:|---:|---:|---:|---:|
| always_off（当前默认 `USE_RERANKER=0`） | 0% | **0.9811** | **0.9906** | **0.9930** | 0 | 0 ms |
| always_on（全量精排） | 100% | 0.8491 | 0.9099 | 0.9246 | 8 | ~3250 ms |
| threshold=0.30, margin=0.02 | 8% | 0.9623 | 0.9744 | 0.9727 | 0.6 | ~246 ms |
| threshold=0.45, margin=0.02 | 8% | 0.9623 | 0.9744 | 0.9727 | 0.6 | ~246 ms |
| threshold=0.55, margin=0.02（旧默认） | 13% | 0.9434 | 0.9602 | 0.9619 | 1.06 | ~430 ms |
| threshold=0.70, margin=0.02 | 17% | 0.9434 | 0.9602 | 0.9619 | 1.36 | ~552 ms |

拆分数据集：

| 子集 | 基线 hit@1 | always_on hit@1 | 0.45 门控 hit@1 / 触发率 | 0.55 门控 hit@1 / 触发率 |
|---|---:|---:|---:|---:|
| eval 抽样（40 题） | 1.0000 | 0.8500 | 0.9750 / 10% | 0.9750 / 15% |
| holdout（13 题） | 0.9231 | 0.8462 | 0.9231 / 0% | 0.8462 / 8% |

## 结论与决策

1. **全量 CrossEncoder 精排明显劣于当前融合排序**（hit@1 0.9811 → 0.8491，且延迟约 +3.2s/查询），与该库长中文条目、模型领域不匹配有关；**默认保持 `USE_RERANKER=0`**。
2. 低置信度门控将精排调用降到 8%–17%，成本大幅下降；但在触发子集上 CrossEncoder 仍会拉低排序（eval 抽样 1.00→0.975，holdout 0.9231→0.8462）。
3. 若硬件充足且必须开启，**`threshold=0.45, margin=0.02` 优于旧默认 0.55**：触发率更低（8% vs 13%），53 题 hit@1 更高（0.9623 vs 0.9434），holdout 零触发不退化。因此已将 `RERANK_CONFIDENCE_THRESHOLD` 默认值从 0.55 调整为 **0.45**。
4. 后续可在更长上下文截断（仅对 excerpt 精排）或换用中文/多语言 reranker 后重新评估；本报告不构成“reranker 普遍无效”的结论，只反映当前模型与数据组合。

## 复现

```bash
QDRANT_URL=http://127.0.0.1:6333 \
DOCQA_REGISTRY=data/eval_restore_sqlite/registry.sqlite \
uv run python scripts/tune_reranker.py --eval-sample 40 --pairs-per-query 8 --out data/rerank_tuning.json
```
