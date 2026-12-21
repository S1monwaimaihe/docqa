# 上下文 Token 成本对比

> 实验脚本：`scripts/analyze_tokens.py`（原始结果：`data/token_cost_report.json`）  
> 数据：`eval_set.json` 中 137 道正例问答题；统一使用本地 `BAAI/bge-small-zh-v1.5` tokenizer 计量（相对比例可靠；DeepSeek tokenizer 绝对值会略有差异）。  
> 单价示例：输入 **$0.27 / 1M tokens**（`.env` 可配 `LLM_PRICE_INPUT_PER_1M`）。

## 对比策略

| 策略 | 说明 |
|---|---|
| `full_library` | 把整个知识库所有页文本塞进 Prompt（约 11.6 万 tokens） |
| `target_doc_pages` | 只塞目标文档的全部页文本（跨文档题按全库） |
| `top8_pages_full` | 混合检索 top-8 完整块文本 |
| `top4_pages_full` | 当前默认 top-4 完整块文本（`build_prompt` 实测） |
| `top2_pages_full` | 只取 top-2 完整块 |
| `top4_excerpt_only` | top-4 但只放 ≤180 字摘录（前端高亮同款 excerpt） |

## 结果（137 正例平均）

| 策略 | 平均 tokens | 中位数 | p95 | 最大值 | 输入成本 / 1k 次查询 | 相对全库节省 |
|---|---:|---:|---:|---:|---:|---:|
| full_library | 116,388.7 | 116,388.0 | 116,401.4 | 116,412 | $314.25 | — |
| target_doc_pages | 22,363.6 | 18,286.0 | 116,387.6 | 116,401 | $60.38 | 80.79% |
| top8_pages_full | 1,072.1 | 1,025.0 | 1,563.4 | 3,102 | $2.89 | 99.08% |
| **top4_pages_full（当前默认）** | **739.1** | **699.0** | **939.0** | **2,544** | **$2.00** | **99.36%** |
| top2_pages_full | 547.8 | 522.0 | 677.8 | 1,162 | $1.48 | 99.53% |
| top4_excerpt_only | 634.0 | 609.0 | 840.2 | 1,004 | $1.71 | 99.46% |

## 说明与取舍

- **RAG 的核心收益量化**：相比全库直塞，top-4 检索把输入上下文从 **116k → 739 tokens（-99.36%）**；相比“只塞整本文档”，也节省 **96.7%**，相当于输入成本从 $60.38/千次降到 **$2.00/千次**。
- 与真实评估报告交叉核对：v0.3.1 完整单轮评估（155 题，含多轮/模板差异）平均 prompt 637 tokens、completion 346 tokens，与 `top4_pages_full` 的 739 tokens 同一量级；说明模拟计量与线上实际消耗一致。
- 输出 token（约 350–360/答）与输入量级相近；按示例价格（输出 $1.10/1M）单次回答成本约 `$0.0002 + $0.0004 ≈ $0.0006`，10k 次约 **$6**。
- `top2` 更省但会损失多页条目上下文；`top4_excerpt_only` 比 top4 再省 14% token，且只保留最相关行，可作为低预算 Demo 或长文档场景的候选策略（当前默认保留完整 top-4 块，保证条目多页信息不丢）。
- 公开 Demo 的预算熔断：`LLM_DAILY_BUDGET_USD` 基于真实 `usage` 统计的每日 token 成本，跨 worker 写入共享 `llm_daily_usage` 表；`/ask` 与 `/ask/stream` 在调用 LLM 前检查，超限返回 429。

## 复现

```bash
QDRANT_URL=http://127.0.0.1:6333 \
DOCQA_REGISTRY=data/eval_restore_sqlite/registry.sqlite \
uv run python scripts/analyze_tokens.py --dataset eval_set.json \
  --input-price-per-1m 0.27 --out data/token_cost_report.json
```
