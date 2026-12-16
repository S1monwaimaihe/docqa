# docqa · 个人文档问答助手

上传文档，基于 RAG 回答提问并给出引用来源。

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
- [ ] W7 测试与评估
- [ ] W8 Docker 与收尾

## 快速开始
待补

## 进度记录
- 2026-12-16 初始化项目
- 2026-12-16 W1–W6 完成（细节见上方进度列表）
