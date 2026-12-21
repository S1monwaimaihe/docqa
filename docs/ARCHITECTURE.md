# 架构与设计取舍

![架构图](assets/architecture.svg)

## 组件与职责

| 模块 | 职责 |
|---|---|
| `static/index.html` | 单页前端：登录、文档/会话、SSE 流式、引用弹层与图片图库、批量上传任务、反馈、分享/导出、账号安全/管理后台 |
| `app.py` | FastAPI 路由与中间件：认证/CSRF/限流/审计、文档/会话/反馈/共享/导入导出、`/ask` 与 `/ask/stream`、指标聚合 |
| `auth.py` | `UserStore`（SQLite）：用户/邮箱/TOTP/API Token/重置 token/上传任务/反馈/审计/共享限流，PBKDF2 密码与 HMAC 无状态令牌 |
| `store.py` | `DocumentStore`：Qdrant 页块+条目父块、SQLite 注册表（v4）与共享、schema 迁移、索引 epoch、租约 |
| `conversation.py` | `ConversationStore`：会话/消息/只读分享（v3）、消息分页与归属校验 |
| `ingest.py` / `entries.py` / `ocr.py` | PDF 解析、页类型/编号提取、条目父块合并、整页 OCR 与内嵌图 OCR（可选） |
| `rag.py` | 检索：提问改写（`rewrite.py`）→ 向量召回 + 中文二元组 BM25 → RRF → 规则加权 → 低置信度 CrossEncoder → 摘录选择 |
| `citations.py` | 引用页/范围解析、grounding 校验（`/ask`、SSE、`eval.py` 共用） |
| `metrics.py` | Prometheus 指标、共享 SQLite worker 快照聚合、每日 LLM 用量/预算 |
| `watcher.py` | 上传目录轮询、SQLite 租约选主、幂等入库状态 |
| `scripts/` | 备份/恢复、迁移、去重、镜像清理、计划备份、压测、Demo 文档/初始化、评估实验脚本 |
| `deploy/` | 生产/演示 Compose、Caddy、Prometheus 告警/抓取、Grafana Dashboard |

## 关键数据流

1. **上传**：前端 `POST /documents`（同步）或 `POST /documents/uploads`（异步任务表 + 后台线程池）→ 校验魔数/大小/页数/解析超时/队列 → 解析分页 → 向量化 → Qdrant 写页块 → 按 CT/T 编号合并条目父块 → 更新 SQLite 注册表与 `index_epoch` → 审计。
2. **检索**：
   - 问题中显式文档别名限制检索范围；提取 `CT-xxx`/`T-xxx` 编号做 `codes` 过滤二次召回 +0.5；
   - Qdrant 向量 top-N + 内存 BM25（中文二元组）top-N → RRF 融合（默认 0.6/0.4，可配）；
   - 业务加权：封面/目录意图 +0.05、文档别名+编号配对 +0.3、引号短语 +0.5；被条目覆盖的 detail 页不重复占位；
   - 可选低置信度 CrossEncoder（默认 `USE_RERANKER=0`；开启后仅当 top 向量分/差距低于阈值才精排）；
   - 多页条目按问题词面重叠选择命中页并生成 ≤180 字摘录与偏移。
3. **生成与校验**：Prompt 标注 `[文件名 第X页]` 来源；`/ask` 发现引用不可溯源自动重答一次并选更优结果；`/ask/stream` 流结束发 `event: warning`；可选 LLM-as-judge 仅用于离线评估。
4. **多 worker 同步**：共享 SQLite 为单一事实源——`index_epoch` 驱动各 worker 按需重建 chunks/BM25 缓存；watcher 用 `services_locks` 租约选主；指标按 worker 快照合并；图片缓存临时文件 + `os.replace` 原子写；令牌密钥由 `AUTH_SECRET` 或 `data/.auth_secret` 共享。

## 数据模型摘要

- `DocumentStore` v4：`documents`（含 `source_path/owner_id/tags/folder`）、`document_shares`、`upload_watch_state`、`services_locks`、`schema_meta`、`index_meta`。
- `ConversationStore` v3：`sessions`（owner_id）、`messages`、`session_shares`、`schema_meta`。
- `UserStore` v4：`users`（email/totp/token_version/disabled/lock）、`audit_log`、`feedback`、`upload_jobs`、`api_tokens`、`password_reset_tokens`、`rate_limit_events`、`schema_meta`。
- Qdrant：`doc_chunks` 集合，512 维 Cosine；payload 含 `doc_id/filename/page/kind/text/codes`，条目父块额外含 `pages/page_texts/entry_code/entry_title`。

## 设计取舍

| 选择 | 原因 | 代价 / 何时替换 |
|---|---|---|
| SQLite WAL 作为控制面存储 | 单机零运维、事务/迁移简单、多 worker 通过文件锁与 epoch 即可共享 | 单写者与文件系统耦合；多机/高写入需 PostgreSQL |
| 本地 BM25 + 向量 RRF（非 Qdrant 原生稀疏） | 不重建集合即可混合检索，中文二元组效果可解释、可离线调参 | 内存随语料增长、无法分布式；大语料可迁移 Qdrant sparse vectors/ES |
| 页面块 + 条目父块双层 | 保留跨页战术条目上下文，又避免 detail 页重复占位 | 需 `entry_schema_version` 重建条目 |
| 低置信度 CrossEncoder 默认关闭 | 实测长中文条目上用 bge-reranker-base 全量精排反而降 hit@1 且 +3.2s；门控降低开销但未超越融合排序 | 见 [RERANK_TUNING.md](RERANK_TUNING.md)；换模型/GPU 后重评 |
| 单页原生 JS | 零构建、部署简单、静态资源可控，便于把精力放在 RAG/后端 | 组件复用与工程化弱；大型前端应迁 Vite/TS |
| 每 worker 独立 embedding 模型 | 进程内推理无 RPC、延迟稳定 | 内存随 worker 线性增长（实测 1→2 worker 约 402→961MiB） |
| 公开 Demo 使用单容器内嵌 Qdrant / 独立命名卷 | 无外部 DB 依赖，便于 Fly/VPS 一键部署 | 非高可用；正式生产仍建议独立 Qdrant 与备份 |

## 目录结构

```
app.py auth.py store.py conversation.py ingest.py entries.py rag.py rewrite.py citations.py
metrics.py watcher.py ocr.py images.py llm.py mailer.py totp.py config.py constants.py
static/index.html
scripts/        backup/restore/migrate/dedupe/prune/scheduled_backup/load_test/bench_ask/
                generate_demo_docs/seed_demo/tune_reranker/analyze_tokens
deploy/         docker-compose.prod.yml Caddyfile.example prometheus-* grafana-dashboard.json demo/
tests/          pytest 单元/集成 + e2e/ Playwright
docs/           本目录（架构/评估/安全/运维/实验报告/截图）
eval.py eval_set.json eval_holdout.json eval_multiturn.json
```
