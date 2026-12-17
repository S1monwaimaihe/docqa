# docqa · 文档问答助手（RAG）

[![CI](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml/badge.svg)](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml)

上传/管理多个 PDF 文档，基于检索增强问答并给出 `[文件名 第X页]` 引用来源；支持命令行、FastAPI 接口（含 SSE 流式）和单页网页界面。

## 快速开始

### 本地运行

前置：Python 3.12+、[uv](https://docs.astral.sh/uv/)、Docker（运行 Qdrant）、已配置 `.env`（复制 `.env.example` 后填 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL=deepseek-flash`）。

```powershell
docker compose up -d qdrant        # 启动 Qdrant 向量库（http://localhost:6333）
uv sync                            # 安装依赖（含 pytest）
uv run python build_index.py       # 把默认 Anubis PDF 入库到 Qdrant（doc_id=anubis，可重复执行覆盖）
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000 即可选择/上传文档并提问。默认连接 `QDRANT_URL=http://localhost:6333`，可用环境变量覆盖 `QDRANT_URL`、`QDRANT_COLLECTION`；不想用 Docker 时也可设 `QDRANT_URL=data/qdrant_local` 使用 Qdrant 嵌入式本地目录（仅适合临时调试）。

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
- 上传的 PDF 存放在 `data/uploads/`，文档注册表在 `data/registry.sqlite`（SQLite）；Qdrant 数据在 `qdrant-data` 卷。
- 健康检查：`curl http://localhost:8000/health` → `{"status":"ok","chunks":201}`。
- 镜像约 **2.2 GB**：`pyproject.toml` 通过 `[[tool.uv.index]]` + `[tool.uv.sources]` 把 torch 固定为 PyTorch CPU 索引（`2.15.0+cpu`），避免拉取十几 GB 的 CUDA 依赖；`uv` 缓存使用 BuildKit cache mount，不写入镜像层（需 BuildKit，Docker Desktop 默认开启）。
- Qdrant 使用 `qdrant/qdrant:v1.20.4`；若 Docker Hub 直连不通，可先从镜像源拉取并 tag（例如 `docker pull docker.1ms.run/qdrant/qdrant:latest; docker tag docker.1ms.run/qdrant/qdrant:latest qdrant/qdrant:v1.20.4`）。

### 测试与评估

```powershell
uv run pytest -q          # 31 passed：test_rag 10 / test_store 3 / test_llm 8 / test_api 10
uv run python eval.py     # 评估集 45 题（37 正例 + 8 负例，跨 anubis / orion 两个文档），结果写入 data/eval_report.json
```

持续集成：`.github/workflows/ci.yml` 在每次 push / PR 到 `main` 时自动执行 `uv sync --frozen` 与 `uv run pytest -q`（测试用 dummy `DEEPSEEK_API_KEY`，Qdrant 用 `:memory:` 模式，无需外部服务、不调用真实模型）。

最近一次评估（2026-12-17，模型 `deepseek-flash`，Qdrant 多文档模式）：

| 指标 | 结果 |
|---|---|
| 正例 / 负例通过 | 37/37、8/8 |
| 平均延迟 | 1.77 s |
| 平均 tokens | prompt 661 / completion 284（45 题合计 29736 / 12761） |
| 与 W2 全文基线相比 | prompt 约 19.7k → 661（约 -97%） |

> 多文档评估使用 `fixtures/orion.pdf`（两页英文模拟文档，`doc_id=orion`），由 `eval.py` 自动入库；其中包含跨文档隔离负例（在 orion 文档下询问 CT-001 应拒答）和同页冲突负例。

检索离线对比（32 个正例，按目标页是否在 top-k）：纯向量 `hit@1 0.969 / hit@4 1.000 / MRR 0.984`；向量 + BM25 RRF `hit@1 0.969 / hit@4 1.000 / MRR 0.984`。混合检索在字面查询上把正确页从第 2 提到第 1（如「从B黑屋门口柱子跳投B外火的是哪个条目」→ 第 29 页），但在目录类问题上可能让封面页挤到第一，整体 top-4 召回不变，作为字面兜底保留。

重排序实验（A3）：接入 `BAAI/bge-reranker-base`（粗召回 top-15 → 精排 top-4）；纯重排在同一评估集上 `hit@1 0.969→0.844`、`MRR 0.984→0.917`，CPU 每次检索额外约 1.4s，因此**默认关闭**（`USE_RERANKER=0`），代码与单测保留可选开关（`USE_RERANKER=1` 开启，需本地已有该模型缓存）。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单页网页界面（`static/index.html`，含文档选择/上传/删除） |
| GET | `/health` | 健康检查，返回切块数 |
| GET | `/documents` | 文档列表 `{"documents": [{"id", "filename", "pages", "chunks", "created_at"}]}` |
| POST | `/documents` | multipart 上传 PDF（字段 `file`），同步解析/向量化入库；201 / 400 / 409（重复）/ 413（>50MB） |
| DELETE | `/documents/{doc_id}` | 删除文档及 Qdrant 中全部向量与上传文件，204 |
| POST | `/ask` | `{"question": "...", "doc_id": null}` → `{"answer": "...", "sources": [{"page", "score", "doc_id", "filename"}]}` |
| POST | `/ask/stream` | SSE 流式：`event: sources` → 多次 `data: {"delta": "..."}` → `event: done` |

- `doc_id` 可选：不传 = 检索全部文档；传入不存在文档返回 404。
- 上传文档 ID 取文件内容 sha256 前 10 位（同内容重复上传返回 409）。

## 架构

```
static/index.html ── 文档列表/上传/删除 + fetch/ReadableStream（POST /ask/stream，解析 SSE）
        │
        ▼
app.py（FastAPI）── /documents（同步上传入库、列表、删除）+ /ask、/ask/stream（doc_id 可选过滤）
        ├── ingest.py  PDF 解析 → 页级切块 + kind/codes 元数据 → bge-small-zh 向量化
        ├── rag.py     Retriever（Qdrant 向量 + 中文 BM25 RRF + doc_id/kind 过滤；可选 reranker）
        ├── store.py   DocumentStore：Qdrant（docqa_chunks，512 维 Cosine）+ SQLite 注册表
        └── llm.py     chat / chat_stream → DeepSeek（超时重试、LLMError、日志）
config.py（pydantic-settings ← .env）   log.py（统一日志格式与降噪）
data/uploads/（上传 PDF）  data/registry.sqlite（文档注册表）  qdrant-data 卷（向量与 payload）
```

核心过程：`ingest.py`/`build_index.py` 按页切块、打类型标签（cover / toc / section / detail）、提取 `CT-xxx`/`T-xxx` 编号并向量化写入 Qdrant → 提问时 Qdrant 按 `doc_id`/`kind` 过滤做向量召回（编号命中额外按 `codes` 过滤并 +0.5 加权），同时在内存块上计算中文二元组 BM25，RRF 融合取 top-4 → 拼出带 `[文件名 第X页]` 标记的上下文 → 模型依据资料作答并标注来源 → `eval.py` 校验关键词与引用页码是否落在期望页。

## 范围与后续

当前版本（A4 完成）支持**多文档 RAG 问答**：多 PDF 上传/列表/删除、按 `doc_id` 过滤、Qdrant 向量库 + SQLite 注册表、网页端选择/上传文档与文件名级引用。

后续可继续演进（非当前范围）：

- 文档数较大时的后台异步入库/进度查询（当前上传为同步返回，上限 50MB）
- Qdrant 稀疏向量原生混合检索、rerank 精排重新评估（当前可选、默认关闭）
- 用户鉴权、限流与多租户隔离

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
