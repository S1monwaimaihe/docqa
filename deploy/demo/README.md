# Demo 部署（公网 / 本地）

Demo 使用**独立的 compose 项目、命名卷与端口（127.0.0.1:8001）**，与生产实例互不影响；示例数据是 `scripts/generate_demo_docs.py` 生成的虚构 PDF，无版权风险。

## 一键启动（本地或 VPS）

```bash
# 1) 准备配置
cp deploy/demo/.env.demo.example deploy/demo/.env.demo
#    编辑 .env.demo：填入 DEEPSEEK_API_KEY、AUTH_SECRET（openssl rand -hex 32）
#    VPS 场景同时设置 DEMO_DOMAIN 与 DEMO_EMAIL（Caddy 自动 HTTPS）

# 2) 构建并启动（VPS + HTTPS）
docker compose -f deploy/demo/docker-compose.yml --env-file deploy/demo/.env.demo up -d --build
#    仅本地调试（不启动 Caddy）：在文件末尾追加服务名 qdrant volume-init docqa

# 3) 初始化演示账号与示例文档（首次一次即可，幂等）
docker compose -f deploy/demo/docker-compose.yml --env-file deploy/demo/.env.demo exec -T docqa \
  uv run --no-sync python scripts/seed_demo.py --docs-dir /demo-docs \
  --username demo --password Starport2026

# 4) 验证
curl -s http://127.0.0.1:8001/ready
```

演示账号默认 `demo / Starport2026`；`ALLOW_REGISTRATION=0` 关闭公开注册，`LLM_DAILY_BUDGET_USD=1.0` 在每个 `/ask`、`/ask/stream` 前检查跨 worker 的当日 token 成本，超限返回 429（需同时配置 `LLM_PRICE_INPUT_PER_1M/OUTPUT_PER_1M`）。

## 用 Fly.io / Render / 小 VPS

- **小 VPS（推荐）**：安装 Docker + 将域名 A 记录指向服务器，放行 80/443；按上面步骤设置 `DEMO_DOMAIN` 后 `up -d`，Caddy 自动申请 HTTPS 证书。`docqa` 只监听 `127.0.0.1:8001`，不直接暴露。
- **Fly.io**：参考 `fly.toml`（单容器 + 内嵌 Qdrant 本地目录 `QDRANT_URL=/app/data/qdrant_local` + `/models` 卷缓存 embedding 模型），设置 secrets：`DEEPSEEK_API_KEY`、`AUTH_SECRET`、`LLM_DAILY_BUDGET_USD` 等；首次启动后运行 `fly ssh console` 执行 `seed_demo.py`。
- **Render**：Docker Web Service，使用仓库 `Dockerfile`；环境变量同上（`QDRANT_URL=/app/data/qdrant_local`），持久磁盘挂载 `/app/data` 与 `/models`。

> 公开 Demo 注意事项：不要提交 `.env.demo`；建议关闭注册、使用独立演示账号、开启每日预算；示例 PDF 不要替换为有版权的真实资料。
