# 运维手册（Runbook）

## 1. 服务拓扑

| 形态 | 文件 | 端口 | 说明 |
|---|---|---|---|
| 本地开发 | `docker-compose.yml` / 直接 uvicorn | 8000 / Qdrant 6333 | `./data` bind mount，适合开发 |
| 生产（推荐） | `deploy/docker-compose.prod.yml` | `127.0.0.1:8000` + Caddy 80/443 | 命名卷（sqlite/uploads/images/backups/models）+ 独立 Qdrant 卷 `docqa_qdrant-data`；`volume-init` 修权限 |
| Demo | `deploy/demo/docker-compose.yml` | `127.0.0.1:8001` + Caddy | 独立项目 `docqa-demo`、独立卷、`ALLOW_REGISTRATION=0`、预算熔断、虚构示例 PDF |

## 2. 配置项（关键）

- 必填：`DEEPSEEK_API_KEY`；生产/演示 `AUTH_SECRET`（`openssl rand -hex 32`）。
- 认证/安全：`AUTH_COOKIE_SECURE`、`ALLOW_REGISTRATION`、`CSRF_PROTECTION`、`GROUNDING_RETRY`。
- 存储：`QDRANT_URL`、`QDRANT_COLLECTION`、`DOCQA_REGISTRY`、`METRICS_DB`、`WEB_CONCURRENCY`、`UPLOAD_WATCH_INTERVAL`、`AUTO_INGEST_OWNER`。
- 上传防护：`MAX_UPLOAD_BYTES`、`MAX_PDF_PAGES`、`MAX_INGEST_SECONDS`、`MAX_PENDING_UPLOADS`、`UPLOAD_WAIT_TIMEOUT_SECONDS`。
- OCR：`OCR_EMBEDDED_IMAGES`、`OCR_MAX_IMAGES_PER_PAGE`。
- 检索：`USE_RERANKER`、`RERANK_LOW_CONFIDENCE`、`RERANK_CONFIDENCE_THRESHOLD`（默认 0.45）、`RERANK_MARGIN_THRESHOLD`、`HYBRID_DENSE_WEIGHT`/`HYBRID_SPARSE_WEIGHT`、`DENSE_TOP_N`、`RERANK_TOP_N`、`BM25_K1`/`BM25_B`、`EXCERPT_MAX_CHARS`。
- 成本：`LLM_PRICE_INPUT_PER_1M`、`LLM_PRICE_OUTPUT_PER_1M`、`LLM_DAILY_BUDGET_USD`（0=不限；Demo 默认 1.0）。
- 邮件：`SMTP_HOST/PORT/USERNAME/PASSWORD/FROM/STARTTLS`、`PUBLIC_BASE_URL`。

完整示例见 `.env.example`、`deploy/demo/.env.demo.example`。

## 3. 启动与升级

```bash
# 生产（仓库根目录）
docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build
curl -s http://127.0.0.1:8000/ready

# Demo
cp deploy/demo/.env.demo.example deploy/demo/.env.demo  # 填 key/AUTH_SECRET/DEMO_DOMAIN
docker compose -f deploy/demo/docker-compose.yml --env-file deploy/demo/.env.demo up -d --build
docker compose -f deploy/demo/docker-compose.yml --env-file deploy/demo/.env.demo exec -T docqa \
  uv run --no-sync python -m scripts.seed_demo --docs-dir /demo-docs --username demo --password Starport2026
```

- 升级步骤：改代码 → `docker compose ... up -d --build`（rolling 重建容器）；SQLite 在启动时自动迁移 schema（当前 document_store v4 / conversation_store v3 / user_store v4）。
- 回滚：镜像 tag 保留历史版本（`docqa:0.4.0` 等），将 compose 中 `image` 改回旧 tag 并 `up -d`；**schema 升级后不可直接回滚到不认识新列的旧版本**，需用升级前备份恢复。
- 多 worker：`WEB_CONCURRENCY=2`（本机实测 2 worker 内存约 961MiB；`/ready` 日志会出现多个 `Started server process`）。修改后需重建容器。

## 4. 备份与恢复

```bash
# 容器内备份（写入 docqa_prod_backups 卷，保留最近 7 份）
docker compose -f deploy/docker-compose.prod.yml exec -T docqa \
  uv run --no-sync python scripts/backup.py --data-dir /app/data \
  --sqlite-dir /app/data/sqlite --qdrant-url http://qdrant:6333 \
  --out /app/data/backups/$(date -u +%Y%m%d) --keep 7

# 恢复（先停 docqa；Qdrant 保持运行）
docker compose -f deploy/docker-compose.prod.yml stop docqa
docker compose -f deploy/docker-compose.prod.yml run --rm docqa \
  uv run --no-sync python scripts/restore.py /app/data/backups/20261221 \
  --data-dir /app/data --sqlite-dir /app/data/sqlite --qdrant-url http://qdrant:6333 \
  --recreate-qdrant --clean-uploads
docker compose -f deploy/docker-compose.prod.yml up -d docqa
```

- 定时备份：Linux 用 `deploy/cron.example`；Windows 用 `scripts/install_windows_backup_task.ps1`（注册 `DocqaProdBackup` 每天 03:30，调用 `scripts/scheduled_backup.py`）。任务返回码 0 且备份目录出现新材料为正常。
- 备份内容：`*.sqlite`（online backup）、`uploads/`、`data/*.pdf`、Qdrant 快照（下载后自动删除 Qdrant 端临时快照）；不含可重建的 `images/`；生成 `manifest.json`（SHA256/size）。
- 恢复演练建议每季度在临时目录/新集合做一次，核对文档数、chunks 数、上传文件数与 Qdrant points。

## 5. 可观测性

- 健康：`GET /health`（进程）、`GET /ready`（Qdrant+SQLite，503 表示存储异常）；compose healthcheck 使用 `/ready`。
- 指标：`GET /metrics`（Prometheus 文本，多 worker 聚合）：请求计数/延迟 histogram、慢请求、5xx、LLM 计数/token/成本、watcher、图片失败、`docqa_storage_ready`、磁盘 free/total/ratio、chunks/entries/documents/sessions、uptime。
- 告警：`deploy/prometheus-alerts.yml`（9 条：服务下线、存储未就绪、5xx 比例、LLM 错误率/成本、watcher 错误、慢请求、图片失败、磁盘可用率）。
- Grafana：导入 `deploy/grafana-dashboard.json`（12 面板），数据源变量 `DS_PROMETHEUS`；Dashboard 展示就绪/索引/磁盘/成本、请求速率与延迟分位、LLM 速率与 Token、Watcher、慢请求、图片失败、文档/会话。截图见 `docs/screenshots/`。
- 日志：JSON 行 `AUDIT {...}`、请求访问日志含 `rid method path status elapsed`；容器 json-file 10MB×3。

## 6. 常见故障

| 现象 | 排查/处理 |
|---|---|
| 容器一直 starting / health 不通过 | 看 `docker logs`；模型卷 `/models` 为空会尝试下载失败 → 从已有卷复制模型缓存并 `chown 1000:1000`；确认 Qdrant 可访问 |
| 备份 PermissionError | 新卷属 root → 运行 `volume-init` 或 `docker run --rm -u root -v <vol>:/dst ... chown -R 1000:1000 /dst` |
| SQLite 锁/数据异常（Windows bind mount） | 不要在容器运行时从宿主机写 `data/registry.sqlite`；生产用命名卷（prod compose）；先停容器再跑 restore/backup 宿主命令 |
| 上传 408/413/429 | 408 解析超时（调 `MAX_INGEST_SECONDS`/简化 PDF）；413 超过 `MAX_UPLOAD_BYTES`；429 入库队列繁忙（稍后重试或调 `MAX_PENDING_UPLOADS`） |
| `/ask` 返回 429 且提示“今日演示额度已用完” | Demo 触发 `LLM_DAILY_BUDGET_USD`；等待 UTC 次日或调高预算/价格配置（`llm_daily_usage` 表记录当日用量） |
| 登录失败 429 | 账号连续失败 5 次锁定或 IP 限流；等待锁定窗口或管理员解锁（`users.locked_until`） |
| 回答引用校验失败重答仍失败 | 检查检索 top-4 是否含相关块（用 `/documents/{id}/pages/{page}` 核对原文）；可关闭 `GROUNDING_RETRY=0` 观察原始输出 |
| 索引维度/entry schema 不一致报错 | `uv run python build_index.py --recreate`（重建集合并清空注册表，保留会话）或 `--rebuild-entries`（仅重建条目父块） |
| Grafana 面板无数据 | 检查 Prometheus targets 是否 UP、抓取路径 `/metrics` 是否可达、时间范围与数据源变量是否选中 |

## 7. 测试与验证命令

```bash
uv run ruff check .
uv run mypy
QDRANT_TEST_URL=http://127.0.0.1:6333 OCR_REAL_TEST=1 uv run pytest -q --cov=. --cov-fail-under=90
uv run pytest -q e2e --no-cov
uv run python eval.py --dataset eval_holdout.json --judge --skip-retrieval --out data/eval_holdout_report.json
uv run python scripts/bench_ask.py --workers 1 --latency-ms 300 --concurrency 64 --count 192
```

数据清理（可随时重建）：`uv run python scripts/prune_images.py --max-mb 200 --max-age-days 30 --dry-run`；上传去重 `uv run python scripts/dedupe_uploads.py --apply`。
