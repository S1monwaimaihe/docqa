# docqa · 可验证 RAG 文档问答系统

[![CI](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml/badge.svg)](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-207%20passed-brightgreen)
![coverage](https://img.shields.io/badge/coverage-90.17%25-brightgreen)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

> FastAPI + Qdrant + SQLite 的多用户 RAG 文档问答系统：回答带 `[文件名 第X页]` 引用并可回到原文高亮，内置混合检索、严格评估、多 worker、账号安全与单机生产化运维。

![聊天与引用界面](docs/screenshots/02-chat-citation-image.png)

> 更多实拍截图（登录/引用高亮/文档管理/账号安全/Grafana/审计/CI）：[docs/screenshots/](docs/screenshots/)

**面试作品集一页纸 → [PORTFOLIO.md](PORTFOLIO.md)** · 架构图见 [docs/assets/architecture.svg](docs/assets/architecture.svg) / [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 核心能力

- **可验证回答**：SSE 流式输出、逐条引用 chip 悬停预览/原文高亮、引用页内嵌图缩略图与图库、grounding 校验失败自动重答、流式 warning。
- **检索质量**：页面块 + CT/T 条目父块双层索引；向量 + 中文二元组 BM25 RRF 混合，目录/封面/编号/跨文档配对/引号短语加权，可选低置信度 CrossEncoder（默认关闭，实验见 [docs/RERANK_TUNING.md](docs/RERANK_TUNING.md)）。
- **多用户与安全**：PBKDF2 密码、HMAC 会话令牌、TOTP 2FA、邮箱找回密码、API Token 作用域、CSRF、SQLite 共享限流、审计日志、跨用户隔离与只读共享。
- **文档工作流**：同步/异步批量上传（任务中心 + 拖拽）、标签/文件夹/重命名/版本替换、反馈闭环、会话只读分享、Markdown/JSON/HTML 打印导出、OCR（整页与内嵌图可选）。
- **生产化**：命名卷 Compose、Caddy HTTPS、多 worker（2× 实测 982 QPS `/health`）、Prometheus 9 条告警 + Grafana 12 面板、备份/恢复演练、Windows/Linux 定时备份。
- **演示模式**：`deploy/demo/` 独立栈 + 无版权风险虚构 PDF + 关闭注册 + `LLM_DAILY_BUDGET_USD` 跨 worker 成本熔断。

## 快速开始

```bash
# 1) 本地运行
cp .env.example .env          # 填 DEEPSEEK_API_KEY；生产/演示设置 AUTH_SECRET（openssl rand -hex 32）
docker compose up -d qdrant   # 本地 Qdrant
uv sync
uv run uvicorn app:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000 ，首个注册账号自动成为管理员

# 2) Docker 运行
docker compose up -d --build
docker compose exec docqa uv run --no-sync python build_index.py   # 或网页上传 PDF

# 3) Demo 栈（独立卷/端口 8001，示例 PDF 与账号初始化见 deploy/demo/README.md）
```

生产部署、Caddy HTTPS、备份恢复、Grafana 导入与故障排查见 **[docs/RUNBOOK.md](docs/RUNBOOK.md)**。

## 质量与验证

```bash
uv run ruff check . && uv run mypy                           # 30 个生产/脚本文件通过
QDRANT_TEST_URL=http://127.0.0.1:6333 OCR_REAL_TEST=1 \
  uv run pytest -q --cov=. --cov-fail-under=90               # 207 passed，覆盖率 90.17%
uv run pytest -q e2e --no-cov                                # Playwright 12 passed
uv run python eval.py --retrieval-only                       # 离线检索 hit@1=1.0 / MRR=1.0 / nDCG@4=0.9986
uv run python eval.py --dataset eval_holdout.json --judge --skip-retrieval  # holdout 18/18，judge avg 97.2
uv run python scripts/bench_ask.py --workers 1 --latency-ms 300 --concurrency 64 --count 192
```

| 维度 | 结果 |
|---|---|
| 单元/集成测试 | **207 passed**，覆盖率 **90.17%**，mypy **30 文件**，ruff 通过 |
| 前端 E2E | Playwright **12 passed**（引用高亮、图库、上传、分享导出、账号安全、审计、移动端） |
| 评估集 | **164 题**（137 正例 + 27 负例，含 sec01–sec14 红队）；多轮 34 题 |
| 离线检索（137 正例） | page_hit@1/2/4/8 = **1.0**，MRR **1.0**，nDCG@4 **0.9986**，doc/entry hit **1.0** |
| Holdout（新 18 题） | 检索 hit@1 **0.9231** / nDCG@4 **0.9716**；LLM+judge **13/13 + 5/5**，judge 平均 97.2 |
| `/ask` 压测（300ms 固定 LLM 桩，64 并发） | 1 worker **84.7 QPS**（p95 0.593s）→ 2 workers **94.5 QPS**（p95 0.528s） |
| 健康接口压测（16 并发） | 1 worker **399 QPS** → 2 workers **982 QPS**（p95 34ms，内存 961MiB） |

> 评估口径、holdout 设计、人工抽检与同源 judge 偏差说明见 [docs/EVALUATION.md](docs/EVALUATION.md)；token 成本对比见 [docs/TOKEN_COST.md](docs/TOKEN_COST.md)。

## API 与配置

- 核心接口：`/ask`、`/ask/stream`、`/documents`（含 `/documents/uploads` 异步任务、`/replace`、`/share`、页面/图片）、`/sessions`（含分享与 HTML 导出）、`/feedback`、`/auth/*`（登录/2FA/找回密码/API Token）、`/admin/*`（用户/审计/反馈导出）、`/share/{token}`（公开只读会话）、`/metrics`、`/ready`。
- 完整接口表与历史细节：[docs/DETAILED.md](docs/DETAILED.md)；环境变量：[.env.example](.env.example)；安全边界：[docs/SECURITY.md](docs/SECURITY.md)。

## 文档导航

| 文档 | 内容 |
|---|---|
| [PORTFOLIO.md](PORTFOLIO.md) | 面试作品集一页纸：定位、30 秒演示、亮点、结果、限制 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构图、数据流、存储模型与设计取舍 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 双轨评估、holdout、人工抽检、judge 偏差与结果 |
| [docs/SECURITY.md](docs/SECURITY.md) | 威胁模型、已实现控制、边界与上线检查清单 |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | 部署/升级/备份/恢复/监控/故障排查 |
| [docs/RERANK_TUNING.md](docs/RERANK_TUNING.md) | CrossEncoder 低置信度阈值调优实验 |
| [docs/TOKEN_COST.md](docs/TOKEN_COST.md) | 上下文 token 成本对比（116k → 739 tokens） |
| [deploy/demo/README.md](deploy/demo/README.md) | Demo 一键部署（本地 / VPS / Fly / Render） |
| [docs/DETAILED.md](docs/DETAILED.md) | 历史完整 README（API 全表、评估历史、发布记录） |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更与验证记录 |

## 范围与限制

单机工程化定位：SQLite + 本地 BM25 + 每 worker 独立 embedding 模型，未做多机分布式、模型训练/微调与第三方安全审计；自建评估集与同源 LLM-as-judge 存在偏差；详见 [docs/EVALUATION.md](docs/EVALUATION.md) 与 [docs/SECURITY.md](docs/SECURITY.md)。生产使用请参考 [docs/RUNBOOK.md](docs/RUNBOOK.md) 与 [docs/SECURITY.md](docs/SECURITY.md) 上线检查清单。

MIT License · 详见 [LICENSE](LICENSE)
