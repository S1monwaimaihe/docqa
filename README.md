# docqa · 文档问答助手（RAG）

[![CI](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml/badge.svg)](https://github.com/S1monwaimaihe/docqa/actions/workflows/ci.yml)

上传 PDF 文档，基于检索增强问答并给出 `[第X页]` 引用来源；支持命令行、FastAPI 接口（含 SSE 流式）和单页网页界面。

## 快速开始

### 本地运行

前置：Python 3.12+、[uv](https://docs.astral.sh/uv/)、已配置 `.env`（复制 `.env.example` 后填 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL=deepseek-flash`）。

```powershell
uv sync                            # 安装依赖（含 pytest）
uv run python build_index.py       # 按页切块 + 向量化，生成 data/index.json 与 data/embeddings.npy（只需一次）
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000 即可提问。

### Docker 运行

镜像不打包 `.env` 和 `data/`（安全 + 体积），索引与模型缓存在运行时挂载：

```powershell
docker build -t docqa:0.1 .

docker run -d --name docqa -p 8000:8000 --env-file .env `
  -e HF_ENDPOINT=https://hf-mirror.com `
  -v "${PWD}\data:/app/data" -v docqa-models:/models docqa:0.1
```

或直接：

```powershell
docker compose up -d --build     # 启动，默认 http://localhost:8000
docker compose down              # 停止
docker compose logs -f           # 看日志
```

- 直连 HuggingFace 正常时可去掉 `HF_ENDPOINT`；容器无法访问外网时无法下载 `bge-small-zh-v1.5`，需保证首次启动可访问 HF 或镜像站。
- 模型缓存保存在 `docqa-models` 卷中，容器重启不会重新下载。
- 健康检查：`curl http://localhost:8000/health` → `{"status":"ok","chunks":201}`。
- 镜像约 **2.1 GB**：`pyproject.toml` 通过 `[[tool.uv.index]]` + `[tool.uv.sources]` 把 torch 固定为 PyTorch CPU 索引（`2.15.0+cpu`），避免拉取十几 GB 的 CUDA 依赖；`uv` 缓存使用 BuildKit cache mount，不写入镜像层（需 BuildKit，Docker Desktop 默认开启）。

### 测试与评估

```powershell
uv run pytest -q          # 24 passed：test_rag 8 / test_llm 8 / test_api 8
uv run python eval.py     # 评估集 38 题（32 正例 + 6 负例），结果写入 data/eval_report.json
```

持续集成：`.github/workflows/ci.yml` 在每次 push / PR 到 `main` 时自动执行 `uv sync --frozen` 与 `uv run pytest -q`（测试用 dummy `DEEPSEEK_API_KEY`，不调用真实模型）。

最近一次评估（2026-12-17，模型 `deepseek-flash`）：

| 指标 | 结果 |
|---|---|
| 正例 / 负例通过 | 32/32、6/6 |
| 平均延迟 | 2.26 s |
| 平均 tokens | prompt 662 / completion 318（38 题合计 25142 / 12096） |
| 与 W2 全文基线相比 | prompt 约 19.7k → 662（约 -97%） |

检索离线对比（32 个正例，按目标页是否在 top-k）：纯向量 `hit@1 0.969 / hit@4 1.000 / MRR 0.984`；向量 + BM25 RRF `hit@1 0.969 / hit@4 1.000 / MRR 0.984`。混合检索在字面查询上把正确页从第 2 提到第 1（如「从B黑屋门口柱子跳投B外火的是哪个条目」→ 第 29 页），但在目录类问题上可能让封面页挤到第一，整体 top-4 召回不变，作为字面兜底保留。

重排序实验（A3）：接入 `BAAI/bge-reranker-base`（粗召回 top-15 → 精排 top-4）；纯重排在同一评估集上 `hit@1 0.969→0.844`、`MRR 0.984→0.917`，CPU 每次检索额外约 1.4s，因此**默认关闭**（`USE_RERANKER=0`），代码与单测保留可选开关（`USE_RERANKER=1` 开启，需本地已有该模型缓存）。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单页网页界面（`static/index.html`） |
| GET | `/health` | 健康检查，返回切块数 |
| POST | `/ask` | `{"question": "..."}` → `{"answer": "...", "sources": [...]}` |
| POST | `/ask/stream` | SSE 流式：`event: sources` → 多次 `data: {"delta": "..."}` → `event: done` |

## 架构

```
static/index.html ── fetch/ReadableStream（POST /ask/stream，解析 SSE）
        │
        ▼
app.py（FastAPI）── lifespan 启动加载 Retriever
        ├── rag.py  Retriever.search()（bge-small-zh 向量 + 中文 BM25 RRF + kind 过滤；可选 reranker）
        │           build_prompt(question, hits)
        │               └── data/index.json + data/embeddings.npy（不在 Git 中）
        └── llm.py  chat / chat_stream → DeepSeek（超时重试、LLMError、日志）
config.py（pydantic-settings ← .env）   log.py（统一日志格式与降噪）
```

核心过程：`build_index.py` 按页（块）切分、打类型标签（cover / toc / section / detail）并向量化 → 提问时对问题向量化，余弦评分（含 `CT-xxx`/`T-xxx` 编号命中 +0.5 加权），同时计算中文二元组 BM25 词面分，按问题类型过滤目录页后用 RRF 融合取 top-4 → 拼出带 `[第X页]` 标记的上下文 → 模型依据资料作答并标注来源 → `eval.py` 校验关键词与引用页码是否落在期望页。

## 范围与后续

当前版本定位为**单文档 RAG 问答**（内置一份 Anubis CT/T 战术库 PDF，页级索引 201 块），检索增强 A1–A3 已完成。

暂不在本版本内（A4 单独迭代）：

- 多 PDF 上传/入库与按文档过滤（`doc_id` 元数据）
- 向量库替换内存 numpy 矩阵（Qdrant / pgvector）
- 网页端文档上传与文档选择
- 重排序默认启用（已实现可选开关，因准确率与延迟不占优默认关闭）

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
