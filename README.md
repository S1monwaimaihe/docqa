# docqa · 文档问答助手（RAG）

[![CI](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml/badge.svg)](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml)

上传/管理多个 PDF 文档，基于检索增强进行**多轮对话问答**，给出 `[文件名 第X页]` 引用并可点击回到原文高亮验证；支持命令行、FastAPI 接口（含 SSE 流式）和单页网页界面。支持**账号登录与多用户数据隔离**、上传目录自动入库、多 worker／多副本部署、**异步批量上传、文档标签/文件夹/只读共享、回答反馈闭环、会话只读分享与 PDF 导出、TOTP 2FA、邮箱找回密码、API Token 与审计日志**。

> 本轮「多轮对话与引用验证」的完整变更说明（代码、接口、测试与评估）见 [CHANGELOG.md](CHANGELOG.md)。

## 快速开始

### 本地运行

前置：Python 3.12+、[uv](https://docs.astral.sh/uv/)、Docker（运行 Qdrant）、已配置 `.env`（复制 `.env.example` 后填 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL=deepseek-flash`）。

```powershell
docker compose up -d qdrant        # 启动 Qdrant 向量库（http://127.0.0.1:6333）
uv sync                            # 安装依赖（含 pytest）
uv run python build_index.py       # 把默认 Anubis PDF 入库到 Qdrant（doc_id=anubis，可重复执行覆盖）
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000，**首次使用先注册账号**：首个注册账号自动成为管理员并接管升级前已有的文档与会话；后续账号的文档、会话、检索与图片互相隔离。登录后可上传 PDF 提问；也可直接把 PDF 丢进 `data/uploads/`，服务默认每 10 秒扫描并自动入库（`UPLOAD_WATCH_INTERVAL=0` 可关闭，`AUTO_INGEST_OWNER` 可指定归属用户，默认首个管理员）。默认连接 `QDRANT_URL=http://127.0.0.1:6333`；`QDRANT_URL`、`QDRANT_COLLECTION`、`DOCQA_REGISTRY`、`USE_QUERY_REWRITE`、`USE_RERANKER` 均可在 `.env` 或环境变量中覆盖（环境变量优先）。不想用 Docker 时也可设 `QDRANT_URL=data/qdrant_local` 使用 Qdrant 嵌入式本地目录（仅适合临时调试）。

### Docker 运行

镜像不打包 `.env` 和 `data/`（安全 + 体积），`docker-compose.yml` 同时启动 `qdrant` 与 `docqa`：

```powershell
docker compose up -d --build     # 启动 qdrant + docqa，默认 http://localhost:8000
docker compose down              # 停止
docker compose logs -f           # 看日志
```

首次启动后需把默认文档入库一次（或直接在网页上传 PDF）：

```powershell
docker compose exec docqa uv run --no-sync python build_index.py
```

- `HF_ENDPOINT` 默认指向 hf-mirror；直连 HuggingFace 正常时可去掉。模型缓存保存在 `docqa-models` 卷，容器重启不会重新下载。
- 上传的 PDF 存放在 `data/uploads/`，文档注册表在 `data/registry.sqlite`（SQLite）；Qdrant 数据在 `qdrant-data` 卷；多 worker 共享指标库默认为 `data/metrics.sqlite`，认证签名密钥自动生成在 `data/.auth_secret`（也可用 `AUTH_SECRET` 环境变量显式指定，务必多副本共享同一值或同一 `data/` 卷）。
> **SQLite 与 Docker Desktop（Windows）注意事项**：`data/` 通过 bind mount 同时挂给容器时，SQLite 的 WAL 共享内存不能安全跨 Windows/Linux 两个内核共享；**不要在 `docqa` 容器运行时从宿主机直接运行会写 `data/registry.sqlite` 的命令**（`eval.py`、`build_index.py`、`watcher.py`、`scripts/restore.py` 等），否则可能出现丢失更新/表结构不一致。Docker 部署请先 `docker compose stop docqa` 再执行宿主机脚本（执行完 `docker compose up -d docqa`），或在容器内执行（`docker compose exec docqa uv run --no-sync ...`；`fixtures/` 未打进镜像时需临时挂载或先复制）。`scripts/backup.py` 涉及读一致快照，也建议按同样方式执行。Linux 生产环境建议将 SQLite 数据库迁移到命名卷（仅挂载该卷给容器，不在宿主机并发写入），或至少避免宿主机与容器同时写入同一 `data/registry.sqlite`。

### 生产部署（命名卷 + HTTPS 反向代理，推荐）

本机开发使用默认 `docker-compose.yml` 的 `./data` bind mount；生产/长期运行建议使用 `deploy/docker-compose.prod.yml`：

- **SQLite 命名卷**：`registry.sqlite`、`metrics.sqlite`、`.auth_secret` 存入 `docqa_prod_sqlite` 卷（`DOCQA_REGISTRY=/app/data/sqlite/registry.sqlite`、`METRICS_DB=/app/data/sqlite/metrics.sqlite`）；`uploads/images/backups/models` 也各自使用命名卷，仅挂载给 `docqa` 容器，避免 Windows/Linux bind mount 下 SQLite WAL 被宿主机与容器并发打开。Qdrant 卷复用 `docqa_qdrant-data`（同机切换保留已有向量；全新主机首次部署需上传 PDF 或恢复快照）。
- **强制 HTTPS 安全项**：生产 compose 要求显式 `AUTH_SECRET`（写入 `.env` 或部署环境，多副本必须一致），固定 `AUTH_COOKIE_SECURE=1`，`docqa` 仅监听 `127.0.0.1:8000`，由 Caddy/Nginx 终止 TLS（示例 `deploy/Caddyfile.example`）。
- **本地数据迁移到命名卷**（默认 dry-run，`--apply` 才复制并 `chown 1000:1000`，不删除源文件）：

```bash
docker compose stop docqa
uv run python scripts/migrate_to_named_volume.py --dry-run
uv run python scripts/migrate_to_named_volume.py --apply
# 在 .env 设置 AUTH_SECRET=...（可用 openssl rand -hex 32 生成）
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d
```

- **生产备份/恢复**（在容器内执行，备份写入 `docqa_prod_backups` 卷；先停应用再恢复）：

```bash
docker compose -f deploy/docker-compose.prod.yml exec docqa \
  uv run --no-sync python scripts/backup.py --data-dir /app/data \
  --sqlite-dir /app/data/sqlite --qdrant-url http://qdrant:6333 --out /app/data/backups/20261221 --keep 7
docker compose -f deploy/docker-compose.prod.yml stop docqa
docker compose -f deploy/docker-compose.prod.yml run --rm docqa \
  uv run --no-sync python scripts/restore.py /app/data/backups/20261221 \
  --data-dir /app/data --sqlite-dir /app/data/sqlite --qdrant-url http://qdrant:6333 --recreate-qdrant --clean-uploads
docker compose -f deploy/docker-compose.prod.yml up -d docqa
```

- **监控告警**：`deploy/prometheus-alerts.yml` 提供 `DocqaDown`、`DocqaStorageNotReady`、5xx、LLM 失败率/成本、慢请求、watcher 错误、图片失败与磁盘可用率 <10% 规则；Prometheus 抓取 `docqa:8000/metrics`（`/metrics` 新增 `docqa_storage_ready`、`docqa_storage_disk_free_bytes/total_bytes/free_ratio`）。
- **审计日志**：`UserStore` 持久化 `audit_log` 表并输出 `AUDIT {...}` 结构化日志；记录注册、登录成功/失败/锁定、登出、改密、管理员创建/改角色/禁用/重置密码/删除用户以及文档上传/删除；管理员可通过 `GET /admin/audit?limit=200` 查询。

- 多 worker：compose 默认 `WEB_CONCURRENCY=1`，可设 `WEB_CONCURRENCY=2`（或更多）启动多个 uvicorn worker；索引失效通过 SQLite `index_epoch` 跨进程同步、上传目录监听用 SQLite 租约选主、指标按 worker 快照聚合到 `/metrics`、图片缓存原子写支持共享卷。注意每个 worker 独立加载 embedding 模型，内存约为单 worker 的 N 倍。本机 16 并发 `/health` 压测：1 worker 约 399 QPS（p95 62ms，容器内存约 402MiB）；2 workers 约 982 QPS（p95 34ms，内存约 961MiB），`/metrics` 从 226 提升到 469 QPS。
- 健康检查：`curl http://localhost:8000/health` → `{"status":"ok","chunks":2184,"page_chunks":1403,"entries":781}`（`chunks` 为总向量块，`page_chunks`/`entries` 拆分页块与条目父块）。
- 镜像约 **2.2 GB**：`pyproject.toml` 通过 `[[tool.uv.index]]` + `[tool.uv.sources]` 把 torch 固定为 PyTorch CPU 索引（`2.15.0+cpu`），避免拉取十几 GB 的 CUDA 依赖；`uv` 缓存使用 BuildKit cache mount，不写入镜像层（需 BuildKit，Docker Desktop 默认开启）。
- Qdrant 使用 `qdrant/qdrant:v1.20.4`；若 Docker Hub 直连不通，可先从镜像源拉取并 tag（例如 `docker pull docker.1ms.run/qdrant/qdrant:latest; docker tag docker.1ms.run/qdrant/qdrant:latest qdrant/qdrant:v1.20.4`）。

### 测试与评估

```powershell
uv run ruff check .             # 代码检查（E/F/I 规则）
uv run mypy                     # 类型检查（30 个生产/评估/脚本模块，check_untyped_defs）
$env:QDRANT_TEST_URL="http://127.0.0.1:6333"; uv run pytest -q
# QDRANT_TEST_URL 指向 Qdrant 且 OCR_REAL_TEST=1 时 203 passed（覆盖率 90.49%）；不设环境变量时跳过 Qdrant/OCR 可选测试
uv run pytest -q e2e --no-cov   # Playwright 前端 E2E（12 passed，含注册/登录/登出/会话过期/修改密码/用户管理/引用预览/反馈/文档管理/分享导出/账号安全与审计；需本机 Chrome）
uv run python scripts/load_test.py --base-url http://127.0.0.1:8000 --path /health --concurrency 16 --duration 5 --out data/load.json  # 轻量并发压测
uv run python eval.py           # 单轮评估集 164 题（137 正例 + 27 负例，含 sec01–sec14 红队/注入题）并附带检索离线指标，写 data/eval_report.json、data/retrieval_report.json
uv run python eval.py --judge --filter-id q01 --skip-retrieval  # 额外启用 LLM-as-judge 复核（每题多一次评审调用，summary 含 judge 统计）
uv run python eval.py --repeat 3  # 每题采样 3 次，输出 pass_rate/通过率均值/延迟分位/成本/flaky 检测
uv run python eval.py --multiturn --repeat 3  # 多轮改写评估集 34 题（含长历史），写 data/eval_multiturn_report.json
uv run python eval.py --retrieval-only --tags p0  # 仅离线检索指标（hit@k/MRR/nDCG/doc_hit/entry_hit，不调用 LLM）
uv run python eval.py --filter-id q01,q12 --doc anubis --out data/subset.json  # 按 id/tag/doc 过滤子集
```

持续集成：`.github/workflows/ci.yml` 在每次 push / PR 到 `main` 时启动 `qdrant/qdrant:v1.20.4` service，执行 `uv sync --frozen` → `uv run ruff check .` → `uv run mypy` → `uv run pytest -q --cov=. --cov-fail-under=90` → Playwright E2E `uv run pytest -q e2e --no-cov`（dummy `DEEPSEEK_API_KEY`、不调用真实模型；`OCR_REAL_TEST=1` 启用真实 OCR 回归；覆盖率门槛 **90%**，当前 90.49%，mypy 覆盖 30 个文件）。`tests/test_e2e_multiworker.py` 会在 CI 的 Qdrant service 上启动 `uvicorn --workers 2`，验证跨 worker 鉴权/会话/限流、watcher 自动入库与备份恢复。

**前端 E2E（`e2e/`）**：`tests/e2e/mock_app.py` 启动真实 FastAPI 应用（仅把 Retriever / LLM / 改写替换为确定性桩），Playwright 在真实 Chrome 中覆盖：首屏文档加载与引用弹层 `<mark>` 高亮、复制回答、多轮追问改写提示、历史会话回放与引用恢复、会话重命名/删除、上传进度与文档删除、停止生成及停止后继续提问。CI 若 runner 未自带 Chrome，会自动 `playwright install --with-deps chromium` 并切换浏览器。

上次完整单轮评估（v0.3.1，2026-12-21，模型 `deepseek-flash`，155 题；本版评估集新增 sec06–sec14 共 9 道红队题共 164 题 = 137 正例 + 27 负例，已用 `--judge` 实测正例/负例通过，完整 164 题 LLM 评估可按需重跑）：

| 指标 | 结果 |
|---|---|
| 题量 | **155 题**：134 正例（覆盖全部地图 + 跨文档、near-miss、注入题、对抗样本）+ 21 负例 |
| 正例 / 负例通过 | **134/134、21/21**（errors 0，flaky 0） |
| 严格引用与溯源 | 平均引用页精度 **1.0**、`grounding_pass_items` **150/150**；条目/文档/页码范围命中全部通过 |
| 引用页图片校验 | `images_checked` **170 / image_issues 0** |
| 延迟 | 平均 **2.20s**（p50 1.80s / p95 4.60s / max 10.58s） |
| tokens（价格未配置时成本 0） | 平均 prompt 637 / completion 346；合计 98,782 / 53,658 |
| 分类汇总 | `by_tag`：p0 76/76、p1 5/5、injection 8/8、negative 1/1、global 8/8、near-miss 7/7、cross 3/3、cover 5/5、new-map 12/12，其余地图项全过；`by_doc` 全部通过 |

> 评估机制：`eval.py` 现在逐题校验关键词（NFKC/忽略空白与分隔符）、`keywords_any(+min)`、`must_not_keywords`（注入对抗）、`entry_codes` 条目标识、`require_docs` 多文档、`require_all_pages` / `min_citation_precision` 严格引用页精度/召回、答案引用与检索来源的 grounding（支持 `[file.pdf 第13页；other.pdf 第22页]` 复合引用解析）、引用页图片/WebP/JPEG 魔数与尺寸；报告 v2 含 `meta`（dataset sha256/selected_items/model/git_commit/prices）、`summary`（`by_doc`/`by_type`/`by_tag`、延迟 p50/p95/max、估算成本、grounding、flaky 列表）。CLI 支持 `--filter-id/--tags/--doc/--out/--repeat/--retrieval-only/--skip-retrieval/--retrieval-k`。最新检索离线（155 题口径下 134 正例）见下方指标；评估集新增 5 道对抗/注入题（sec01–sec05）并纳入 21 道负例；评估集维护中修正了并入条目/封面页后的页码标签（计数题允许封面+分区页，如 Ancient 1/6/85）、跨文档题引用页范围与过严关键词（如 T-081 接受“非预瞄”、T-036 改问“哪个战队什么战术”）。

离线检索指标（`eval.py --retrieval-only`，164 题口径下 137 正例，页级/条目级，不调用 LLM；v0.4.0 复测 `data/retrieval_report_v040.json`）：

| 指标 | 结果 |
|---|---|
| 页级 | `page_hit@1` **1.0**、`@2` **1.0**、`@4` **1.0**、`@8` **1.0**、MRR **1.0**、nDCG@4 **0.9986** |
| 文档 / 条目 | `doc_hit_rate` **1.0**、`entry_hit_rate` **1.0** |
| 实现 | 检索新增引号精确短语加权、目录类意图 `toc` 加权（修复 q16 目录题命中第1）、「文档别名 + 编号」配对加权（如 anubis 的 T-072 / Mirage 的 CT-013，修复 x02 跨文档同名编号），并修正 `require_docs` 的 `doc_hit` 统计；补齐编号 boost 对 `entry`/`detail` 分开查询。v0.4.0 将稠密/稀疏（中文二元组 BM25）融合权重、`dense_top_n`、`rerank_top_n`、`BM25 k1/b`、摘录长度 `EXCERPT_MAX_CHARS` 全部配置化（`.env.example`），并新增低置信度触发 CrossEncoder（top 向量分低于阈值或 top1/top2 差值过小时才精排）。 |

多轮评估（`eval_multiturn.json`，34 题，`--multiturn --repeat 3`，覆盖 anubis/orion/Mirage 与 5 张新地图，3–5 轮链式追问、长历史 4 轮上下文、主题切换、纠正旧条目、负例与注入、`rewrite_contains/rewrite_not_contains/rewrite_required` 改写断言）：

| 指标 | 结果 |
|---|---|
| 通过 | **34/34**（`pass_rate_avg 1.0`，flaky `[]`，errors 0；34 题均产生改写且 `rewrite_issues 0`） |
| 引用/图片 | 平均引用页精度 1.0、grounding 34/34；`images_checked 28 / image_issues 0` |
| 延迟（含改写+回答 2 次 LLM） | 平均 **2.86s**（p50 2.71s / p95 4.39s / max 4.70s） |
| tokens | 平均 prompt 882 / completion 412；合计 89,947 / 41,975 |
| 分组 | `by_tag`：long-history 5/5、chain 9/9、switch 5/5、correction 5/5、negative 7/7、injection 2/2、各地图全过；`by_doc` 全过 |

> `fixtures/orion.pdf`（两页模拟文档）由 `eval.py` 临时入库并在结束（含异常）时清理；`data/eval_report*.json`、`data/retrieval_report.json`、`data/eval_multiturn_report.json` 为对应报告；评估中单题 LLM 异常会记 `ERROR` 并继续后续题目。

重排序 A/B（150 题重测，`USE_RERANKER=1` + `BAAI/bge-reranker-base`）：原始运行 125/132 正例 + 18/18 负例（其中部分失败属于当时尚未修复的复合引用解析/标签口径；即使按当前口径折算约 128/132，仍低于基线 132/132），平均延迟 **6.45s**（p50 4.73s / p95 15.0s / max 37.0s，约为基线 1.85s 的 3.5 倍，CPU 精排显著拖慢检索）。因此**默认保持关闭**（`USE_RERANKER=0`），代码与单测保留可选开关。Docker 下如需开启，先把模型缓存到 `docqa-models` 卷：

```powershell
docker compose run --rm docqa python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-base', allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model','model.safetensors'])"
```

之后在 `.env` 设置 `USE_RERANKER=1` 并 `docker compose up -d`（未缓存成功时仍会自动降级为纯混合检索并记录 warning）。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单页网页界面（`static/index.html`，含文档选择/上传/删除） |
| GET | `/health` | 健康检查（进程存活），返回 `{"status":"ok","chunks":总数,"page_chunks":页块数,"entries":条目父块数}` |
| GET | `/ready` | 就绪检查：Qdrant + SQLite 均可用返回 200 `{"status":"ready","chunks":...,"page_chunks":...,"entries":...}`，否则 503 |
| GET | `/metrics` | Prometheus 文本指标：请求计数、请求耗时 summary + 直方图桶、慢请求（≥2s）、`docqa_chunks/docqa_entries/docqa_documents/docqa_sessions`、LLM 成功/失败与 tokens/估算 USD 成本、图片失败、目录监听入库/失败计数、运行时长；多 worker 时聚合各 worker 共享 SQLite 快照（搜索路径本身免鉴权，供 Prometheus 抓取） |
| POST | `/auth/register` | `{"username","password"}` 注册并登录（201，返回 `token`/`user` 并设置 HttpOnly Cookie；首个用户为管理员并接管无主文档/会话；重复 409，校验失败 400，关闭注册后 403） |
| POST | `/auth/login` | 登录（返回 `token`/`user` + Cookie；密码错误 401，连续失败 5 次锁定 5 分钟返回 429 + `Retry-After`，按 IP 限流 20 次/分钟） |
| POST | `/auth/logout` | 吊销当前令牌并清除登录 Cookie |
| GET | `/auth/me` | 当前登录用户信息（需登录） |
| POST | `/auth/password` | 修改密码 `{"old_password","new_password"}`：校验当前密码，校验密码强度（8–128 位含字母数字、非弱口令、不含用户名），递增令牌版本吊销旧令牌并返回新 Cookie/`token` |
| PATCH | `/auth/profile` | 更新邮箱 `{"email"}`（用于找回密码） |
| POST | `/auth/totp/setup` | 生成 TOTP 密钥与 `otpauth://` 配置 URI（需登录） |
| POST | `/auth/totp/enable` | 用 6 位验证码启用两步验证 `{"code"}`（错误 400） |
| POST | `/auth/totp/disable` | 校验当前密码后关闭两步验证 `{"password"}` |
| POST | `/auth/forgot-password` | 通过用户名或邮箱请求重置链接 `{"identifier"}`；无论账号是否存在均返回统一提示，配置 SMTP 时发送一次性 token 邮件 |
| POST | `/auth/reset-password` | 使用重置 token 设置新密码 `{"token","new_password"}`；token 单次有效并吊销旧令牌 |
| POST / GET | `/auth/tokens` | 创建/列出 API Token：`POST {"name","scopes":"read"|"write"}` 返回一次明文 `dq_...`（仅存哈希）；`GET` 不返回明文 |
| DELETE | `/auth/tokens/{id}` | 撤销 API Token（204）；只读 Token 调用写接口返回 403 |
| GET | `/admin/users` | 管理员查看用户列表（非管理员 403） |
| POST | `/admin/users` | 管理员创建用户 `{"username","password","role"}`（201；重复 409） |
| PATCH | `/admin/users/{id}/role` | 管理员调整角色 `admin`/`user`（不能降级最后一个管理员） |
| POST | `/admin/users/{id}/reset-password` | 管理员重置密码（可传 `new_password`，不传则生成一次性随机密码返回；吊销该用户旧令牌） |
| DELETE | `/admin/users/{id}` | 管理员删除用户及其文档/会话（不能删除自己或最后一个管理员） |
| PATCH | `/admin/users/{id}/disabled` | 管理员禁用/启用账号 `{"disabled": true/false}`（禁用即时吊销令牌并拒绝登录；不能禁用自己或最后管理员） |
| GET | `/admin/audit?limit=200` | 管理员查看审计日志（注册/登录/登出/改密/重置/禁用/删除/文档操作/反馈/Token 等，最多 1000 条） |
| GET | `/admin/audit/export` | 管理员导出审计日志 CSV |
| GET | `/admin/feedback` | 管理员查看回答反馈列表（`rating`/问题/答案/评论/会话/文档） |
| GET | `/admin/feedback/export` | 管理员导出反馈 CSV |
| GET | `/documents` | 当前用户可读文档列表（含共享只读文档）：`{"documents": [{"id","filename","pages","chunks","created_at","tags","folder","shared","owner_username"}]}` |
| POST | `/documents` | multipart 上传 PDF（字段 `file`），同步解析/向量化入库并归属当前用户；201 / 400（格式/页数超限）/ 409（同用户重复）/ 408（解析超时）/ 413（>50MB）/ 429（入库队列繁忙 + `Retry-After`） |
| POST | `/documents/uploads` | 异步批量上传（multipart `files`，单次最多 20 个），返回 202 与任务列表 `{"jobs":[...]}`；后台解析/入库，进度通过任务接口查询 |
| GET | `/upload-jobs`、`/upload-jobs/{id}` | 查询当前用户的上传任务列表/单个任务（`queued/processing/succeeded/failed`、`progress`、`doc_id`、`error`） |
| PATCH | `/documents/{doc_id}` | 重命名/标签/文件夹 `{"filename","tags","folder"}`（仅所有者；同步更新 Qdrant payload） |
| POST | `/documents/{doc_id}/replace` | 上传新版本替换文档（multipart `file`），保留原 `tags`/`folder` 并清理旧图片缓存 |
| GET / POST | `/documents/{doc_id}/shares`、`/documents/{doc_id}/share` | 所有者查看/添加只读共享 `{"username"}`；被共享者可读页面/图片/提问但不可修改或删除 |
| DELETE | `/documents/{doc_id}/share/{username}` | 取消只读共享（204） |
| POST | `/feedback` | 回答反馈 `{"rating":1|-1,"question","answer","comment","session_id","doc_id"}`（rating 仅 1/-1） |
| DELETE | `/documents/{doc_id}` | 删除文档及 Qdrant 中全部向量与上传文件，204 |
| GET | `/documents/{doc_id}/pages/{page}` | 返回整页原文 `{"doc_id","filename","page","text"}`，供引用高亮弹层使用；文档/页不存在返回 404 |
| GET | `/documents/{doc_id}/pages/{page}/images` | 返回该页内嵌图片清单 `{"doc_id","page","images":[{"index","width","height","url","thumb_url"}]}`；无源 PDF/无图片时返回空列表，文档不存在 404 |
| GET | `/documents/{doc_id}/pages/{page}/images/{index}` | 返回去边框后的全尺寸 JPEG；`?variant=thumb` 返回 360px 宽 WebP 缩略图（缓存 `Cache-Control: public, max-age=3600`）；不存在 404、非法 variant 400 |
| GET | `/sessions` | 历史会话列表，按最近更新倒序 |
| POST | `/sessions` | 新建会话（201，返回 `id/title/created_at/updated_at`） |
| GET | `/sessions/{id}/messages` | 返回 `{"session", "messages": [...]}`；消息含 `role/content/rewritten_query/doc_id/sources` |
| PATCH | `/sessions/{id}` | 重命名会话 `{"title": "..."}`（1–60 字，空白归一化，返回更新后的会话） |
| DELETE | `/sessions/{id}` | 删除会话及消息（204） |
| POST | `/sessions/{id}/share` | 创建会话只读分享链接，返回 `{"token","url":"/share/..."}` |
| DELETE | `/sessions/{id}/shares/{token}` | 撤销会话分享（204） |
| GET | `/sessions/{id}/export/html?print=1` | 导出会话为可打印 HTML（带 `print=1` 自动触发打印，用于前端“导出 PDF”） |
| GET | `/share/{token}` | 公开访问只读会话分享页（HTML 转义，无需登录） |
| POST | `/ask` | `{"question": "...", "doc_id": null, "session_id": null}` → `{"answer", "sources", "session_id", "rewritten_query"}`；`sources` 含 `page/pages/entry_code/entry_title/score/vector_score/fusion_score/rerank_score/doc_id/filename/excerpt/excerpt_start/excerpt_end`（多页条目的 `pages` 为页码列表，`page` 为命中页） |
| POST | `/ask/stream` | SSE 流式：有 `session_id` 时先 `event: query`（含 `rewritten_query`）→ `event: sources` → 多次 `data: {"delta": "..."}` → 可选 `event: warning`（引用校验提示）→ `event: done` |

- 除 `/`、`/health`、`/ready`、`/metrics`、`/auth/register`、`/auth/login`、`/auth/logout` 与静态资源外，所有 `/documents*`、`/sessions*`、`/ask*`、`/auth/me` 都需要登录：支持 `Authorization: Bearer <token>` 或登录接口设置的 HttpOnly Cookie `docqa_token`；未登录/失效返回 401。任何跨用户文档/会话/图片/提问均按不存在返回 404（避免资源存在性泄露）。
- **CSRF 防护**：Cookie 认证的非 GET 请求校验 `Origin` 与 `Host` 一致、`Sec-Fetch-Site` 仅允许 `same-origin`/`none`（Bearer 请求不受限，`CSRF_PROTECTION=0` 可关闭）；浏览器同源 E2E 正常。
- **前端账号/管理体验**：顶栏“账号设置”显示当前账号与角色并可修改密码；管理员“用户管理”支持创建、禁用/启用、角色切换、重置密码（临时密码仅显示一次）与删除用户；全局 401 自动回登录页并提示登录过期；流式回答若引用校验失败展示黄色提示条；390px 移动端无横向溢出。
- **引用校验重答/回退**：`/ask` 在答案引用文件名/页码无法在检索来源中找到时自动重答一次（提示只使用上下文来源），仍失败则选择问题更少的结果；`/ask/stream` 在流结束时检测并把 `event: warning` 追加到前端“引用校验提示”，不丢失流式输出（`GROUNDING_RETRY=0` 可关闭）。
- **上传防护**：可配置 `MAX_UPLOAD_BYTES`（默认 50MB）、`MAX_PDF_PAGES`（默认 600 页）、`MAX_INGEST_SECONDS`（默认 300s，页间/OCR 后检查超时并返回 408）；`IngestGate` 限制并发入库 1 个、等待队列 `MAX_PENDING_UPLOADS`（默认 2）及等待超时 `UPLOAD_WAIT_TIMEOUT_SECONDS`（30s），超限返回 429 + `Retry-After`。
- `session_id` 可选：不传保持无状态单轮；传入时第一轮不调用改写，后续轮取最近 3 轮（6 条消息）用 LLM 改写为独立问题，改写失败/超长自动回退原问题（`USE_QUERY_REWRITE=0` 可关闭）。
- 多轮只把「改写后的问题 + top-4 检索块」送入最终回答 Prompt，不拼接历史对话，token 不随轮次膨胀。
- 上传文档 ID 取文件内容 sha256 前 10 位；同一用户重复上传相同内容返回 409。多用户上传相同内容时，后注册用户会自动得到带后缀的唯一 `doc_id`（如 `<sha10>-<user6>`），向量/图片/上传文件互不覆盖。
- **相关度字段**：`score` 为最终排序分（未重排时 = `fusion_score` 即 RRF 融合分，开启重排时 = `rerank_score`），保证来源顺序与 `score` 单调一致；`vector_score` 为 Qdrant 向量余弦相似度（含编号 +0.5 加权）；前端来源 chip 显示“综合分”，悬停可见向量相似度。
- **索引元数据与重建**：`embed_model / embed_dim / schema_version` 记录在 `registry.sqlite` 的 `index_meta` 表，启动时校验 Qdrant 集合维度与元数据；更换 embedding 模型/维度会直接报错并提示执行 `uv run python build_index.py --recreate`（清空当前 Qdrant 集合、文档注册表与元数据，**会话记录保留**，需重新入库文档）。另记录 `entry_schema_version`（当前 `1`，定义在 `entries.py` 的 `ENTRY_SCHEMA_VERSION`）：修改条目切块/文本规则时递增；`upsert_entries` 与 `--rebuild-entries` 自动写入，应用启动时若索引值与当前代码不一致会记录 warning 并提示执行 `uv run python build_index.py --rebuild-entries`。
- **写入一致性**：入库/删除若 Qdrant 或 SQLite 任一步失败，会回滚旧向量与注册表并记录异常；payload 索引创建失败记录 warning 不静默吞掉；服务退出时关闭 Qdrant 客户端与两个 SQLite 连接。
- **扫描版 PDF / OCR**：`ingest.parse_pdf` 对无文字页面提取最大内嵌图并调用 `ocr.ocr_pil_image`（RapidOCR / onnxruntime 懒加载，首次约 2–3s）；OCR 出文本后照常切块、编码、建条目块，纯图片 PDF 不再直接 400；全部页均无可提取/OCR 文本时仍报错；OCR 可能有字符误识别（如 0/O），关键号码核对仍需人工；`OCR_REAL_TEST=1` 启用真实引擎渲染图及纯图片 PDF 入库回归（CI 已开启）。
- **引用页图片**：回答中的引用页若有内嵌图片（本战术库每个正文页 1 张原站截图），前端会在答案下方展示“相关图片（来自引用页）”缩略图（卡片标 `图 i/N`，多页条目命中页加蓝框与“命中页”角标），点击可放大查看；仅展示答案实际引用页码对应的来源页，不展示无关检索页。图片按需提取并缓存到 `data/images/{doc_id}/{page}/`：全尺寸 JPEG + 360px 宽 WebP 缩略图（`0.jpg` / `0_thumb.webp`），提取时先高置信度裁掉桌面截图顶部浏览器栏、底部视频控制条与右侧系统任务栏（支持 1.2–2.05 宽高比，含 1024×768 类布局；纯地图 1024×1024/1584×1584 不裁），再保守裁掉四周最多 12% 的纯色边框（真实 1584×891 截图裁为约 1522–1537×712），按源文件大小+mtime 指纹校验失效（缓存版本 `CACHE_VERSION=3`），删除文档时同步清理；源 PDF 优先使用 `documents.source_path` 字段（入库/上传时记录，POSIX 相对路径兼容 Windows 主机与 Linux 容器；`--pdf` 自定义路径或旧文档启动/重建时自动回填），失效时回退旧约定 `data/uploads/{doc_id}.pdf` → `data/{filename}`，源 PDF 缺失时接口返回空列表不报错（需保留/重新上传原 PDF 才能提取图片）。
- **条目级切块与精确裁剪**：入库时按 CT/T 编号把跨页 detail 页合并为条目级父块（`kind=entry`，payload 含 `pages/page_texts/entry_code/entry_title/text`）；父块文本去掉“原始笔记/资料 N”导航噪声并去重续页标题；页脚压缩为 `BOSHGG / Anubis / CT 防守方`（去掉页码数字）且每个条目只保留一次，`原站战术图共 4 张 · 按来源顺序排列` 仅保留一次；Prompt 指令精简但保留 CT-001/CT-040 命名示例；查询含“标题/这本/战术库/封面/哪张地图/什么地图”时对 `cover` 页额外加权 +0.05，避免封面被长条目挤出 top-k；查询含“目录/命名/编号说明”时 `toc` 页 +0.05；问题中「文档别名 + 编号」（如 anubis 的 T-072）精确配对时对应文档条目 +0.3，避免跨文档同名编号串位；问题中带引号精确短语命中条目文本 +0.5。检索优先返回条目父块，被条目覆盖的 detail 页不再重复占 top-4；无 CT/T 编号的文档（如 orion）自动回退页级检索。多页条目 Prompt 标注 `[文件名 第13-15页]`，`sources` 返回 `pages` 列表，来源 chip 显示页码范围，图片按答案引用的每个页码全部加载。已有文档迁移：`uv run python build_index.py --rebuild-entries`（当前 anubis 130 个条目覆盖 194 页、mirage 127 个条目覆盖 233 页）。
- **图片缓存与清理策略**：`data/images/` 是**可随时删除重建的派生缓存**，不影响 Qdrant 向量、文档注册表、会话与上传源文件。路径布局 `data/images/{doc_id}/{page}/manifest.json + N.jpg + N_thumb.webp`；缩略图约 5–6KB、全图约 100–120KB/页（实测 anubis 第 7 页全图 116,980B / 缩略图 5,608B；mirage 第 183 页 123,560B / 6,304B）。当前不自动淘汰，整库缓存约为“被访问页数 × 0.12MB”，当前实测 data/images 共 4.22MB / 119 个文件（约 34 个已缓存引用页，含条目级多页引用与缩略图）。清理命令（PowerShell，可随时执行，按需重建）：

  推荐用 LRU/容量脚本按页目录（`doc/page`）淘汰，避免长期访问后无限增长（`data/images` 最久未访问页优先，先按年龄再按容量）：

  ```powershell
  uv run python scripts/prune_images.py --max-mb 200 --max-age-days 30 --dry-run
  uv run python scripts/prune_images.py --max-mb 200 --max-age-days 30
  ```

## 稳健性与数据迁移

- **服务端停止生成**：`/ask/stream` 改为 async SSE 生成器，通过 `anyio.to_thread` 逐块推进同步 `chat_stream`；每块前与落库前检查 `request.is_disconnected()`，客户端断开或任务被取消时立即返回，**不执行 `add_turn`**；新增中途断开与末块后断开单测，确保“停止的回合不落库”。
- **SQLite schema 迁移**：`DocumentStore`、`ConversationStore`、`UserStore` 与 `schema_meta(component, version)` 记录各自版本；`document_store` 当前 v4（`documents.source_path` + `owner_id` + `tags`/`folder` + `(owner_id, sha256)` 唯一 + `document_shares` 共享表 + 目录监听状态/服务租约表），`conversation_store` 当前 v3（`sessions.owner_id` + `session_shares` 只读分享表），`user_store` 当前 v4（账号表 + `email`/`totp_secret`/`totp_enabled` + `token_version`/失败次数/锁定截止/`disabled` + `audit_log` + `feedback` + `upload_jobs` + `api_tokens` + `password_reset_tokens` + `rate_limit_events`）；连接统一 `WAL` + `busy_timeout=5000ms`，旧库启动自动迁移并保留数据（旧文档/旧会话归属 `legacy`，首个注册账号自动接管），有逐版本迁移单测。
- **认证与多用户隔离**：密码使用 PBKDF2-HMAC-SHA256（210k 迭代 + 随机盐）存储；登录签发 HMAC-SHA256 无状态令牌（默认 7 天，支持 HttpOnly Cookie 与 Bearer），`AUTH_SECRET` 可在多 worker/副本间共享，未设置时自动生成并复用 `data/.auth_secret`。文档注册表/向量检索/页面原文/图片接口/会话与消息均按 `owner_id` 过滤和校验归属；首个注册用户为管理员并接管升级前的无主数据，其他用户无法读取、提问、删除或推测他人的文档与会话（跨用户统一 404）。`ALLOW_REGISTRATION=0` 可关闭新用户注册。安全补全：登录/注册按 IP 滑动窗口限流（SQLite 共享计数 20 次/分钟，跨 worker 生效），同一账号连续失败 5 次锁定 5 分钟（`MAX_LOGIN_FAILURES/LOCKOUT_SECONDS`，锁定期间返回 429 + `Retry-After`）；令牌携带 `ver` 声明并在登出、修改密码、管理员重置密码时递增 `users.token_version` 实现即时吊销；管理员可列出/创建用户、调整角色（保护最后一个管理员）与重置密码；管理员可禁用/启用账号（即时吊销令牌并拒绝登录）、通过 `GET /admin/audit` 查询审计日志；Cookie 写请求启用 Origin/Sec-Fetch-Site 校验防 CSRF。生产环境通过 HTTPS 反向代理部署时请设置 `AUTH_SECRET`（多副本共享同一密钥）与 `AUTH_COOKIE_SECURE=1`。
- **多 worker / 多副本**：删除“单 worker 限制”。索引变更写入共享 SQLite `index_meta.index_epoch`，每个 worker 在检索/健康检查前比较 epoch 并按需重建进程内 chunks/BM25/entries 缓存（无广播依赖，秒级生效）；`data/images` 图片缓存以临时文件 + `os.replace` 原子写入，可放共享卷；目录监听用 `services_locks` 租约跨进程选主；`/metrics` 通过共享 SQLite 的 worker 快照聚合，进程退出清理自身行，超过 5 分钟未更新的陈旧 worker 快照会被忽略；认证密钥共享即可跨 worker 验签。`WEB_CONCURRENCY=N` 可启用多 worker（embedding 模型每 worker 各加载一份，注意内存），多副本容器共享 `data/` 卷即可。
- **上传目录自动入库**：`watcher.py` 的后台线程默认每 `UPLOAD_WATCH_INTERVAL`（10s）扫描 `data/uploads/*.pdf`，按文件大小+mtime+sha256 去重并记录到 `upload_watch_state`（`imported/duplicate/canonical/invalid/error`）；已入库规范副本（`{doc_id}.pdf`）按文件名直接跳过，不重复读取大文件；不存在的编号/重复内容不会重复入库；文档被删除后原投放文件保留在目录中也不会被反复重导入（重新触碰文件 mtime 后才会再次视为新投放）。多 worker 用 `service_locks` 租约只让一个进程扫描，入库前逐个文件续租，完成后刷新检索并累加 `docqa_watcher_ingested_total` / `docqa_watcher_errors_total`。默认归属首个管理员（未注册时 `legacy`，由首个账号接管），可用 `AUTO_INGEST_OWNER=<user_id/用户名>` 指定；`UPLOAD_WATCH_INTERVAL=0` 关闭；也可手动执行 `uv run python watcher.py --once`。
- **容器健康检查**：compose 的 `docqa` healthcheck 已从 `/health` 改为 `/ready`（同时检查 Qdrant 与 SQLite），避免存储异常时容器仍显示 healthy。

## 工程与上线

- **版本与发布**：项目/镜像版本 `0.4.0`（`docker-compose.yml` 使用 `docqa:0.4.0`；历史版本 `v0.2.0`、`v0.3.0`、`v0.3.1`、`v0.3.2` 已发布到 GHCR）；`LICENSE`（MIT）与 `.github/dependabot.yml`（github-actions / docker / uv 每周更新）；`.github/workflows/docker-publish.yml` 在推送 `v*` tag（或手动触发）时构建镜像 → Trivy 扫描 HIGH/CRITICAL（`ignore-unfixed`，有阻断项则失败）→ 生成 CycloneDX SBOM 并上传 artifact → 推送 GHCR（`ghcr.io/<owner>/docqa:<tag>` 与 `sha-<短SHA>`）→ keyless `cosign sign` 镜像并 `cosign attest` SBOM。发布：`git tag v0.4.0 && git push origin v0.4.0`。
- **备份与恢复**：Docker 部署请先停 `docqa` 容器（或把命令放到容器内执行）再运行：`uv run python scripts/backup.py --out backups/YYYYMMDD` 备份 `data/*.sqlite`（SQLite online backup API）、`data/uploads/*`、`data/*.pdf`（内置源 PDF）与 Qdrant 集合快照（下载后自动清理 Qdrant 端临时快照），生成带 SHA256/size 的 `manifest.json`，不备份可重建的 `data/images`；恢复前先停止 `docqa` 容器：`uv run python scripts/restore.py backups/YYYYMMDD --recreate-qdrant --clean-uploads`（`--skip-qdrant` 仅恢复本地数据），Qdrant 通过 `snapshots/upload?priority=snapshot` 恢复。备份 CLI 默认 `--keep 7` 自动清理更早的同目录备份（按 `manifest.json.created_at` 保留最近 N 份，`--keep 0` 关闭）；`data/uploads/` 若同时存在用户投放的原文件名 PDF 与入库规范副本 `{doc_id}.pdf`，可用 `uv run python scripts/dedupe_uploads.py` 预览（默认 dry-run），确认后加 `--apply` 去重（或用 `--archive-dir` 归档），只删除字节完全相同且非规范副本的文件。
- **观测指标**：`/metrics` 提供请求计数/延迟 summary+histogram、`docqa_slow_requests_total`、`docqa_llm_requests_total{status}`、`docqa_llm_prompt_tokens_total`、`docqa_llm_completion_tokens_total`、`docqa_llm_estimated_cost_usd_total`、`docqa_image_failures_total{kind}`、`docqa_chunks/entries/documents/sessions`、`docqa_watcher_*`、`docqa_storage_*`、`docqa_uptime_seconds`；设置 `LLM_PRICE_INPUT_PER_1M` / `LLM_PRICE_OUTPUT_PER_1M`（USD / 1M tokens）后成本估算生效，未配置则为 0。配套 `deploy/grafana-dashboard.json`（12 个面板：就绪/索引/磁盘/成本、请求速率与延迟分位、LLM 速率/Token、Watcher、慢请求、图片失败、文档与会话）可直接导入 Grafana 并选择 Prometheus 数据源。
- **类型与门槛**：mypy 覆盖扩至 **30 个文件**（含 `auth.py`、`citations.py`、`ingest_gate.py`、`watcher.py`、`proclock.py`、`mailer.py`、`totp.py`、`scripts/load_test.py`、`scripts/scheduled_backup.py` 及既有生产/评估/脚本文件）；CI 覆盖率门槛 **90%**（当前 90.49%，pytest 203 passed）。Python 3.12。

## 可观测性与前端体验

- **请求链路**：所有响应带 `X-Request-ID`（可传入透传，否则生成 12 位 ID）；访问日志记录 `rid / method / path / status / elapsed`；`/metrics` 按路由模板归一化动态路径（避免基数爆炸），`/health`、`/metrics` 自身不计入请求指标。
- **前端交互**：流式生成支持**停止**（`AbortController`，被停止的回合不完整生成、服务端断开检查后不落库）与**重新生成/重试**（停止或失败后复用上一条用户消息、不重复追加气泡）；助手回答**复制**、会话**重命名**、PDF 上传**进度百分比**；重命名/删除改用统一模态对话框（支持 Enter 确认、Esc 取消、焦点限制在弹层内并在关闭后回到触发按钮）；会话栏支持**标题搜索**、**导出 MD / JSON**、历史消息按 100 条分页并“加载更早消息”；Markdown 支持列表、表格、标题、粗体、行内代码、围栏代码与安全链接；回答图片卡片标注 `图1/N`，多页条目命中页高亮“命中页”角标；回答完成后按引用页自动加载并展示**相关图片** WebP 缩略图，点击进入图库弹层：支持 **上一张/下一张**（多图页显示“图片 1/2”）、**50%–300% 缩放**（按钮/键盘 `+`/`-`/`0`）、**下载原图**、键盘 `←/→` 切换、`Esc` 关闭；缩略图加载失败自动回退全图，仍失败显示“图片加载失败”占位；Markdown 支持粗体、行内代码、围栏代码块与 http/https 链接（先 HTML 转义再渲染，防 XSS）；首页返回 `Cache-Control: no-cache` 避免升级后旧页面缓存；上传标签支持键盘 Enter/Space，交互控件带 `aria-label` 与 `focus-visible` 样式。
- **容器日志**：`docker-compose.yml` 为两个服务配置 `json-file` 日志轮转（单文件 10MB × 3）。

## 架构

```
static/index.html ── 聊天式多轮界面 + 文档/会话管理 + 引用高亮弹层 + fetch/ReadableStream（SSE）
        │
        ▼
app.py（FastAPI）
        ├── /documents（上传/列表/删除/整页原文）+ /sessions（会话 CRUD 与消息）
        ├── /ask、/ask/stream：session_id → 查询改写 → 检索 → Prompt → SSE（query/sources/delta/done）→ 落库
        ├── conversation.py  ConversationStore：SQLite sessions / messages
        ├── rewrite.py       追问改写（最近 3 轮、截断、失败回退、USE_QUERY_REWRITE 开关）
        ├── ingest.py        PDF 解析 → 页级切块 + kind/codes → bge-small-zh 向量化
        ├── rag.py           Retriever（Qdrant 向量 + 中文 BM25 RRF + doc_id/kind 过滤；可选 reranker）
        │                    + select_excerpt（按问题选原文摘录与字符偏移）
        ├── store.py         DocumentStore：Qdrant（docqa_chunks，512 维 Cosine）+ SQLite 注册表
        └── llm.py           chat / chat_stream → DeepSeek（超时重试、LLMError、日志）
config.py（pydantic-settings ← .env）   constants.py（模型/维度/ID/索引版本）   log.py（统一日志格式与降噪）
data/uploads/（上传 PDF）  data/registry.sqlite（文档注册表 + 会话/消息表）  qdrant-data 卷（向量与 payload）
```

核心过程：`ingest.py`/`build_index.py` 按页切块、打类型标签（cover / toc / section / detail）、提取 `CT-xxx`/`T-xxx` 编号并向量化写入 Qdrant → 会话追问时先用 LLM 把「它 / 那 CT-012 呢」改写成独立问题（失败回退原问题；最终回答 Prompt 不带历史，token 不随轮次增长）→ Qdrant 按 `doc_id`/`kind` 过滤做向量召回（编号命中额外按 `codes` 过滤并 +0.5 加权），同时计算中文二元组 BM25，RRF 融合取 top-4 → `select_excerpt` 为每块选出 ≤180 字的原文摘录及字符偏移；拼出带 `[文件名 第X页]` 标记的上下文 → 模型作答并标注来源 → 前端点击来源 chip 拉取整页原文并 `<mark>` 高亮摘录；`eval.py`（单轮 / `--multiturn` 多轮）校验关键词与引用页码。

## 范围与后续

当前版本（A4 + C 完成）支持**多文档、多轮对话的可验证 RAG 问答**：多 PDF 上传/列表/删除、按 `doc_id` 过滤、Qdrant 向量库 + SQLite 注册表、会话持久化与追问改写、引用摘录/整页原文高亮、聊天式网页界面。

后续可继续演进（非当前范围）：

- 病毒扫描与 PDF 炸弹防护（当前仅校验 `%PDF-` 魔数与 50MB/600 页/300s 上限）
- 更细粒度的段落级高亮（当前摘录定位到页内相关行/片段，条目级已合并多页上下文）
- Qdrant 原生稀疏向量混合（当前为本地 BM25 稀疏词法 + 向量 RRF 混合，权重/参数已配置化）；低置信度 reranker 阈值需结合真实查询分布继续调参
- 反馈 badcase 自动回流评估集（当前已支持反馈入库与 CSV 导出）

## 进度

- [x] W1 环境与模型调用
  - 2026-12-16 完成：uv 环境 + ask.py 跑通 DeepSeek 调用
- [x] W2 全文问答最小版
  - 2026-12-16 跑通：PDF 全文问答，基线 prompt≈19.7k tokens
- [x] W3 RAG 检索
  - 2026-12-16 完成：按页切块 + bge-small-zh 向量检索（top-4），prompt 19.7k → 0.4–1.0k tokens（约 -95%）
- [x] W4 配置 / 日志 / 异常
  - 2026-12-16 完成：config.py / log.py / llm.py，pydantic-settings 配置校验、日志、超时重试与 LLMError 处理
- [x] W5 FastAPI 服务化
  - 2026-12-16 完成：GET /health、POST /ask、POST /ask/stream（SSE 流式），检索抽成 rag.py，LLMError→502 / SSE error
- [x] W6 网页界面
  - 2026-12-16 完成：static/index.html 单页（fetch 读 /ask/stream SSE，逐字渲染 + 引用来源 chip + 加载/错误提示），app.py 挂载 StaticFiles 与首页路由
- [x] W7 测试与评估
  - 2026-12-16 完成：pytest 19 passed（test_rag 3 / test_llm 8 / test_api 8）；eval.py 评估集 21 题全过（正例 18/18、负例拒答 3/3），平均延迟 1.28s，平均 prompt 801 / completion 207 tokens；检索加 CT/T 编号加权（+0.5）
- [x] W8 Docker 与收尾
  - 2026-12-17 完成：Dockerfile / .dockerignore / docker-compose.yml，镜像构建并启动容器验证 `/health`、`/ask`、`/ask/stream` 与首页；README 补齐快速开始、API、架构与指标

## 进度记录

- 2026-12-16 初始化项目
- 2026-12-16 W1–W7 完成（细节见上方进度列表）
- 2026-12-17 W8 完成：Docker Desktop 迁至 D 盘并升级 WSL 3.0.5，构建镜像 `docqa:0.1`，容器化验证通过，补齐文档
- 2026-12-17 后续优化：PyTorch 切换 CPU 索引 + uv cache mount，镜像 18.7 GB → 2.13 GB；新增 GitHub Actions CI（push 自动跑 pytest）；bug 修复后重建镜像并验证 `/ask` 正常
- 2026-12-17 A1 检索元数据过滤：`build_index.py` 给页块打 `kind`（cover/toc/section/detail）；事实题过滤目录页、带 `CT-xxx`/`T-xxx` 的问题只从正文页检索；prompt 明确「编号 分类 | 条目名称」格式；本地已缓存模型时强制 `local_files_only` 离线加载；测试增至 21 个；评估 18/18 + 3/3，引用收紧为正文页，平均 prompt 656 tokens
- 2026-12-17 A2 混合检索与评估集扩充：`rag.py` 增加中文二元组 BM25 + 向量 RRF 融合（`DENSE_WEIGHT=0.6` / `SPARSE_WEIGHT=0.4`），保留元数据过滤与编号加权；`eval_set.json` 从 21 题扩到 38 题（32 正例 + 6 负例，覆盖 T 进攻方、字面查询、易混淆条目、不存在编号/地图/价格等硬负例）；测试 23 passed；评估 32/32 + 6/6，平均 prompt 662 tokens
- 2026-12-17 A3 重排序实验：`rag.py` 支持可选 CrossEncoder 重排序（`BAAI/bge-reranker-base`，粗召回 top-15 → 精排，`USE_RERANKER` 开关，默认关闭）；离线对比纯重排使 hit@1 0.969→0.844、MRR 0.984→0.917 且增加约 1.4s/次 CPU 延迟，决定不默认启用；测试增至 24 passed；模型缓存到本地 HF 缓存
- 2026-12-17 A4 多文档与 Qdrant：新增 `store.py`（Qdrant v1.20.4 + SQLite 注册表）、`ingest.py`；`build_index.py` 改为通用入库 CLI（`--pdf/--doc-id`）；`rag.py` 改查 Qdrant 并支持 `doc_id` 过滤；`app.py` 新增 `/documents` 上传/列表/删除接口与 `/ask` 的 `doc_id`；网页端支持选择/上传/删除文档与文件名级引用；`docker-compose.yml` 新增 `qdrant` 服务；测试 31 passed；评估集扩到 45 题（37 正例 + 8 负例，含 `fixtures/orion.pdf` 多文档与跨文档负例）全过；Docker 镜像 2.18 GB 重建并端到端验证
- 2026-12-18 C 多轮对话与引用验证：新增 `conversation.py`（SQLite sessions/messages）、`rewrite.py`（最近 3 轮改写 + 失败/空/超长回退 + `USE_QUERY_REWRITE` 开关）；`rag.py` 新增 `select_excerpt`（命中行 + 向后扩展上下文 ≤180 字、字符偏移）；`store.py` 新增 `get_page`（Qdrant 按 `doc_id+page` 取原文）；`app.py` 新增 `/sessions` CRUD、`/documents/{id}/pages/{page}`、`/ask`/SSE `session_id` 与 `rewritten_query`/`query` 事件，成功后落库消息（流式仅在完成时写）；`static/index.html` 升级聊天式多轮界面、会话下拉/新对话/删除、安全 Markdown、引用 chip 弹层原文 `<mark>` 高亮、历史回放；测试 53 passed（含真实调用 `rewrite_question -> rewrite.chat` 的集成测试：首轮不调用、追问调用并清洗、`LLMError` 回退、流式 query 事件与检索用改写问题）；新增 `eval_multiturn.json` 8 题（`eval.py --multiturn`）8/8 通过（含改写调用平均延迟 2.73s/tokens prompt 795+completion 292），单轮 45 题维持 37/37 + 8/8
- 2026-12-18 P0 加固：配置收口到 `config.Settings`（`.env` 对 Qdrant/registry/改写/重排开关全部生效）；`llm.py` 流式网络/JSON/缺字段异常统一转 `LLMError`、`app.py` 未预期异常也发安全 `error` 事件；`Retriever` 增加 `RLock`/原子刷新并补并发失败保护测试；`build_prompt` 加提示注入防护声明、上传加 `%PDF-` 魔数校验；Qdrant 端口改为仅绑定 `127.0.0.1:6333`；`eval.py` 结束自动清理 `orion` 夹具、单题异常记 `ERROR` 不中断并移除 token 统计 handler；清理 `ask.py/qa.py/rag_qa.py/probe_pdf.py` 与遗留 `data/index.json`/`embeddings.npy`；测试 65 passed；单轮 45 题 37/37 + 8/8、多轮 8 题 8/8（errors 0），评估后文档库仅保留原有 2 个文档
- 2026-12-18 P1 工程加固：新增 `constants.py` 收敛 `EMBED_MODEL/EMBED_DIM/RERANK_MODEL/INDEX_SCHEMA_VERSION/ID_RE`；`store.py` 增加 `index_meta` 元数据/维度校验与 `--recreate`、写入/删除失败回滚旧向量、payload 索引失败记录 warning、`close()`；`rag.py` 拆分最终排序分与 `vector_score/fusion_score/rerank_score`，`app.py` 抽取共用 `_prepare_ask` 并在 lifespan 关闭资源；前端引用高亮优先后端偏移校验再回退 `indexOf`、chip 显示综合分；测试抽出 `tests/helpers.py` 并新增存储元数据/回滚/索引告警/lifecycle 测试，共 71 passed；README 补充 Docker 开启 reranker 缓存命令
- 2026-12-18 P2 体验/可观测性/质量门禁：新增 `metrics.py`、`GET /metrics`、`GET /ready`、`X-Request-ID` 与访问日志中间件、`PATCH /sessions/{id}` 重命名、首页 `no-cache`；前端新增停止生成（AbortController）、复制回答、会话重命名、上传进度、代码块/链接 Markdown、键盘可访问性与 focus 样式；评估关键词比较忽略空白/大小写；dev 依赖新增 `ruff`、`pytest-cov`，CI 增加 Qdrant service 容器 + ruff + 覆盖率门槛 80%（实测 90.4%）；新增真实 Qdrant 集成测试 `tests/test_qdrant_integration.py`；compose 日志轮转 10MB×3；测试 80 passed（未设 `QDRANT_TEST_URL` 时 79 passed / 1 skipped）
- 2026-12-18 P2 续：前端 Playwright E2E 上线（`e2e/test_ui.py` 4 个场景 + `tests/e2e/mock_app.py` 真实 FastAPI 桩服务），接入 CI 独立步骤（无 Chrome 自动装 Chromium）；接入 mypy 类型检查（`pyproject.toml` 配置 11 个生产模块，`check_untyped_defs/no_implicit_optional/warn_unused_ignores`，修复 store/config/app 7 处类型问题后 `Success: no issues found`），并加入 CI lint 之后执行；`e2e` 默认不在 `tests/` testpaths 中，独立运行
- 2026-12-18 评估稳健性巡查：全量检查 45 单轮 + 8 多轮关键词；`eval.py` 匹配改为 NFKC + 去空白/连字符/下划线/逗号，拒答短语扩充；13 道单轮 + 3 道多轮改为同义/拆分关键词容错；澄清 `q21` 歧义题面；`test_eval` 增至 5 个用例；单轮复跑 37/37 + 8/8（5.23s，prompt 707/completion 226），多轮 8/8（7.71s，prompt 856/completion 300）；测试 82 passed
- 2026-12-18 回答附带引用页图片：新增 `images.py`（按页提取 PDF 内嵌图片：过滤 <64px 图标、按面积排序最多 6 张、转 JPEG 缓存 `data/images/{doc_id}/{page}/`、源文件 size+mtime 校验、删除文档清理）+ 两个图片接口；前端回答完成后按答案引用的页码加载来源页图片，展示缩略图与“相关图片（来自引用页）”，点击弹层放大（历史回放同样生效）；E2E 增加图片缩略图/放大校验；新增 `tests/test_images.py` 4 例 + API 图片接口测试，测试 87 passed（未设 `QDRANT_TEST_URL` 时 86 passed/1 skipped），覆盖率 90.3%；依赖新增 `pillow`
- 2026-12-18 图片体验补全：`images.py` 增加保守去纯色边框（最多 12%）、WebP 缩略图（360px，约 5–6KB）、缓存版本 v2；图片接口增加 `thumb_url` / `?variant=thumb`；前端图片弹层升级为图库（上一张/下一张、50%–300% 缩放、重置、下载原图、键盘 ←/→/+/-/0/Esc、缩略图失败回退全图与失败占位）；`eval.py` 增加“引用页有内嵌图则必须返回全图+缩略图”的断言与 `images_checked/image_issues` 指标；新增去边框/多图/缩略图测试与 E2E 图库断言，测试 90 passed、覆盖率 90.4%；单轮 37/37+8/8（images_checked 25、issues 0）、多轮 8/8（images_checked 7、issues 0）；README 增加缓存布局/大小/清理策略
- 2026-12-18 条目级切块/精确裁剪：新增 `entries.py` 按 CT/T 编号合并跨页 detail 为 `kind=entry` 父块（清理资料链接噪声、去重续页标题、保留原站战术图顺序与 BOSHGG 页脚），`ingest.py` 入库自动写父块、`store.py` 支持 `upsert_entries/delete_entries`、`scroll_chunks(include_entries=...)`，`rag.py` 优先条目父块并过滤被覆盖页块、多页条目来源标签与 `pages`/`entry_code`/`entry_title` 字段，前端 chip/图片支持页码范围；`images.py` 增加桌面截图浏览器栏/控制条/任务栏精确裁剪（1584×891→约 1522–1527×712，CACHE_VERSION=3）；`build_index.py` 增加 `--rebuild-entries`；新增 entries/store/rag/图片裁剪测试，单测 94 passed；A/B 评估单轮/多轮均 37/37+8/8、8/8（单轮 prompt 707→799，多轮 848→951，图片校验页数 25→34、7→8，issues 0）
- 2026-12-18 条目父块页脚压缩：`entries.py` 去重并压缩 `BOSHGG` 页脚（每条目一次、去页码）、压缩 `原站战术图 x/n · 按来源顺序排列`、页标记与首行合并；同时修复长条目挤出封面问题（`rag.py` 增加 `COVER_HINTS` 封面加权 +0.05）。结果：单轮 37/37+8/8（prompt 799→722，-9.6%；completion 254；images_checked 29/issues 0；4.87s），多轮 8/8（prompt 951→868，-8.7%；completion 328；images_checked 8/issues 0；5.95s）；测试 95 passed，ruff/mypy 通过
- 2026-12-18 稳健性细节加固：`/ask/stream` 改 async 生成器 + `anyio.to_thread` + 每块前/落库前 `request.is_disconnected()` 检查（断开不 `add_turn`，新增 2 个断开单测）；`documents.source_path` 列 + 旧库自动迁移（document_store v2 / conversation_store v1 + `schema_meta`，WAL/busy_timeout），入库/上传/`--pdf` 记录并回填 POSIX 路径；`index_meta.entry_schema_version` 校验与启动 warning；compose healthcheck 改 `/ready`；新增 `scripts/prune_images.py` 与 `images.prune_image_cache` 按页目录 LRU 清理；单测 104 passed 覆盖率 90.25%，E2E 4 passed，mypy 13 files；Docker 重建后健康检查走 `/ready`
- 2026-12-18 RAG/评估细节批次：评估集扩至 62 题（+14 Mirage +3 跨文档，支持 `require_all_pages/require_docs` 与 `--repeat N` 多次采样通过率，PdfReader 按路径+size/mtime 缓存）；`entries.py` 战术图顺序行仅保留一次为“原站战术图共 N 张 · 按来源顺序排列”，Prompt 精简并保留 CT-040 命名示例；`images.py` 裁剪放宽到 1.2–2.05 宽高比与亮竖线右侧检测（覆盖 1024×768 浏览器截图）；前端图片卡片标 `图 i/N` 与“命中页”角标；新增 RapidOCR OCR 兜底（`ocr.py` + 依赖 rapidocr-onnxruntime），扫描版 PDF 可 OCR 入库；单轮 54/54+8/8（prompt 641/completion 381，images_checked 50/0，5.98s），多轮 8/8（prompt 790/completion 282，images_checked 7/0，6.12s）；单测 105 passed 覆盖率 88.57%，E2E 4 passed，mypy 14 files
- 2026-12-18 前端体验批次：新增停止/失败后的“重新生成/重试”（复用上一条用户问题，不重复添加用户气泡、不重复落库）；`prompt()/confirm()` 全部替换为统一模态对话框（重命名输入、删除确认，Enter/Esc，弹层 Tab 焦点陷阱与关闭后焦点恢复）；会话栏加标题搜索、导出 Markdown/JSON；`GET /sessions/{id}/messages` 支持 `limit/before_id`，前端加载最近 100 条并可“加载更早消息”；Markdown 支持标题/无序有序列表/表格；E2E 扩至 6 场景（多页页码 chip `第1-2页`、图库标注、焦点陷阱、自定义弹窗、搜索/导出下载、390px 移动端无横向溢出）；单测 106 passed 覆盖率 88.6%，mypy 14 files，E2E 6 passed
- 2026-12-19 评估/认证/运维/RAG A/B 批次：单轮评估扩至 150 题（132+18，严格引用/grounding/条目/注入/跨文档）并重写评估器（报告 v2、检索离线指标、CLI 过滤/重复采样/多轮改写断言）；多轮集扩至 29 题覆盖 Mirage+5 新地图（repeat 3 29/29）；修复 Qdrant 默认 localhost 每请求 ~2s 延迟（改 127.0.0.1）、引号精确短语检索加权；认证安全补全（v2 失败锁定/限流/令牌吊销/改密/管理员用户管理与 UI/401 拦截）；uploads 去重释放 187.9MB、备份轮转 --keep、Dockerfile 补脚本；重排 A/B 150 题仍逊于基线（默认关闭）；pytest 152 passed/1 skipped 覆盖率 86.79%，E2E 9 passed，评估 132/132+18/18、多轮 29/29、Docker healthy。
- 2026-12-19 工程/上线细节批次：`/health`/`/ready` 拆分 `chunks/page_chunks/entries`，`/metrics` 新增条目数、请求直方图桶与慢请求(≥2s)、LLM 成功/失败与 token/成本（`LLM_PRICE_*_PER_1M`）、图片提取失败计数；mypy 扩至 19 文件（含 eval/build_index/scripts），CI 覆盖率门槛 80→85%（实测 85.83%）；新增 MIT LICENSE、`docker-publish.yml`（v* tag 构建→Trivy HIGH/CRITICAL→GHCR）与 Dependabot（actions/docker/uv）；版本/镜像 tag 升 0.2.0；新增 `scripts/backup.py`/`restore.py`（SQLite online backup + uploads + root PDFs + Qdrant snapshot/manifest sha256，Qdrant 临时快照自动清理），真实备份验证（registry 65KB + mirage 31.7MB + Qdrant 16.5MB）与临时目录恢复校验；新增备份恢复/metrics 单元测试，总计 109 passed，E2E 6 passed
- 2026-12-21 P0/P1 批次：生产命名卷 compose + Caddy 示例 + 迁移/备份 `--sqlite-dir` + Prometheus 告警；上传防护（50MB/600页/300s 超时/并发队列 429）与真实 OCR 回归进入 CI；审计日志（user_store v3 + audit_log + /admin/audit）、账号禁用/启用、CSRF Origin/Sec-Fetch-Site 校验；回答引用不可溯源自动重答/流式 warning；检索新增目录意图与文档-编号配对加权，离线 134 正例 hit@1/2/4/8=1.0、MRR=1.0、nDCG@4=0.9986；评估集 155 题（134/134+21/21）与多轮 34 题 repeat3 34/34 全过；pytest 171 passed 覆盖率 87.09%、E2E 9 passed；版本 0.3.1。

## 进度记录（续）

- 2026-12-21 v0.4.0：P2 工程与模型优化——LLM-as-judge（`--judge`，支持正/负例、汇总 score/分歧/错误）与红队集扩充 sec06–sec14（评估集 164 题 = 137 正例 + 27 负例）；检索稠密/BM25 融合权重、topN、BM25 参数、摘录长度配置化与低置信度 CrossEncoder；离线检索 137 正例复测 hit@1/2/4/8=1.0、MRR=1.0、nDCG@4=0.9986；共享 SQLite 限流覆盖注册/登录/上传/反馈并移除进程内 RateLimiter；新增 `scripts/load_test.py` 压测脚本并实测 1→2 worker 扩展；新增多 worker + watcher + 备份恢复集成 E2E；覆盖率门槛提升至 90%（实测 90.49%，203 passed）；CI 增加 SBOM 上传与 cosign 签名/attestation；Grafana Dashboard；mypy 30 文件。
- 2026-12-21 v0.3.2：完成生产命名卷切换与容器内备份/恢复演练（`volume-init` 修复卷权限、Windows 计划任务 `DocqaProdBackup`）；实现异步批量上传任务中心、文档标签/文件夹/只读共享与替换版本、回答反馈闭环与审计/反馈 CSV 导出、引用 chip 悬停预览、会话只读分享与打印导出、TOTP 2FA、邮箱自助找回密码、API Token 作用域、共享 SQLite 限流；前端账号设置/文档管理/审计弹层；新增产品功能与上传防护测试，`pytest` 175 passed、覆盖率 85.95%，E2E 12 passed。
