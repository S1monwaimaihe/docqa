# docqa · 面试作品集一页纸

> **一句话定位**：把“能答、可验证、可运维”做完整的本地 RAG 文档问答系统——FastAPI + Qdrant + SQLite，多用户隔离、引用可回到原文高亮、混合检索与严格评估、单机生产化部署与可观测性一条龙。

![架构图](docs/assets/architecture.svg)

## 30 秒演示路径

1. 登录演示账号（或注册新账号）→ 选择示例文档。
2. 提问 `CT-001 的战术名称是什么？` → 流式回答 + `[文件名 第X页]` 引用。
3. 点击引用 chip → 弹层显示整页原文并 `<mark>` 高亮摘录；引用页内嵌图以缩略图/图库展示。
4. 点击 👍/👎 反馈；打开「导出 PDF / 分享」；管理员可看审计日志与用户管理。
5. 运行 `uv run python eval.py --retrieval-only` 或查看 CI / 评估报告，复现指标。

> 公网 Demo 入口：见 [deploy/demo/README.md](deploy/demo/README.md)（若未部署则按其中一键启动）；演示数据为脚本生成的**无版权风险**示例 PDF，不包含真实战术库原件。

## 4 个技术亮点

1. **检索质量可度量**：页块 + CT/T 条目父块双层索引；向量 + 中文二元组 BM25 稀疏混合（RRF）、目录/封面/编号/跨文档配对/引号短语加权、低置信度 CrossEncoder；164 题严格评估集（含 27 道负例与 redteam 注入题）与离线检索指标。
2. **引用可信**：引用解析与 grounding 校验共享 `citations.py`；`/ask` 引用不可溯源时自动重答一次并回退更优结果；SSE 流式在结束时检查并发送 warning；前端逐条引用预览/原文高亮/图片证据。
3. **单机生产化**：SQLite 共享限流与审计、user/document/conversation schema 版本化迁移、`index_epoch` 跨 worker 缓存同步、上传目录 watcher 用 SQLite 租约选主、异步上传任务表、备份/恢复演练、命名卷 + Caddy HTTPS。
4. **工程门禁**：pytest 207 passed、覆盖率 90.17%、mypy 30 文件、Playwright E2E 12 场景、多 worker + watcher + 备份恢复集成 E2E；CI 含 ruff / mypy / pytest / E2E / Trivy / GHCR / CycloneDX SBOM / cosign 签名。

## 结果速览

| 维度 | 结果 |
|---|---|
| 测试 | `pytest` **207 passed**（`QDRANT_TEST_URL` + 真实 OCR），覆盖率 **90.17%**，mypy **30 文件** |
| 前端 E2E | Playwright **12 passed**（引用高亮/图库/上传/分享导出/账号安全/审计/移动端） |
| 评估集 | **164 题**（137 正例 + 27 负例，含 sec01–sec14 红队题）；多轮 34 题 |
| 离线检索（137 正例） | page_hit@1/2/4/8 = **1.0**，MRR **1.0**，nDCG@4 **0.9986**，doc/entry hit **1.0** |
| 生成质量 | 上一轮 155 题严格评估 134/134 正例 + 21/21 负例；`--judge` 正例 score 95 / 负例 97.5 |
| 性能（16 并发 `/health`） | 1 worker ≈ **399 QPS**（p95 62ms，内存 402MiB）→ 2 workers ≈ **982 QPS**（p95 34ms，内存 961MiB） |
| 生产健康 | 容器 `docqa:0.4.1` healthy，2184 chunks（1403 页块 + 781 条目），`docqa_storage_ready=1.0` |
| 截图 | 8 张实拍：登录/引用+图片/原文高亮/文档管理/账号安全/Grafana Dashboard/管理员审计/GitHub Actions |

## 已知限制（面试时主动说明）

- **规模边界**：单机 SQLite + 本地 BM25 + 每 worker 独立 embedding 模型；未做分布式向量库/消息队列/多机压测。
- **模型边界**：使用现成 embedding/reranker/LLM，无训练或微调；eval 为自建集，LLM-as-judge 与回答模型同源，存在自评偏差；holdout 与人工抽检见 [docs/EVALUATION.md](docs/EVALUATION.md)。
- **安全边界**：应用级认证/CSRF/2FA/限流/审计，但未做邮箱验证、SSO、病毒扫描、TOTP 密钥加密存储与审计防篡改；生产需配合 HTTPS、密钥管理与平台费用上限。
- **前端边界**：单文件原生 JS，重功能交互与移动端适配，但不是前端工程化/框架深度展示。
- **成本边界**：单次问答成本依赖 LLM 价格配置；公开 Demo 关闭注册/提供演示账号并启用限流与预算熔断。

## 截图

`docs/screenshots/`：`01-login`、`02-chat-citation-image`、`03-citation-highlight`、`04-doc-manage`、`05-account-security`、`06-grafana-dashboard`、`07-admin-audit`、`08-github-actions`（CI 运行记录，数据来自 GitHub Actions）。

## 深入阅读

- 架构与设计取舍：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 评估方法与 holdout / judge 说明：[docs/EVALUATION.md](docs/EVALUATION.md)
- 安全边界与威胁模型：[docs/SECURITY.md](docs/SECURITY.md)
- 运维手册（部署/备份/恢复/告警）：[docs/RUNBOOK.md](docs/RUNBOOK.md)
- 演示部署：[deploy/demo/README.md](deploy/demo/README.md)
- 完整历史文档：[docs/DETAILED.md](docs/DETAILED.md)
