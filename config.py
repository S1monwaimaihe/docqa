from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    deepseek_api_key: str
    deepseek_model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/chat/completions"
    timeout: float = 60.0
    max_retries: int = 3
    # 可选：LLM 计费单价（USD / 1M tokens），仅用于 /metrics 成本估算；默认 0 表示不计价
    llm_price_input_per_1m: float = 0.0
    llm_price_output_per_1m: float = 0.0
    # 每日 LLM 成本预算（USD；0 表示不限制；需同时配置上方单价，公开 Demo 建议开启）
    llm_daily_budget_usd: float = 0.0

    # 认证：留空时自动在注册表同目录生成/复用 .auth_secret（多 worker 共享即可）
    auth_secret: str = ""
    auth_cookie_secure: bool = False
    allow_registration: bool = True
    # 上传目录自动入库扫描间隔（秒）；0 关闭
    upload_watch_interval: float = 10.0
    # 目录自动入库归属用户（user_id 或用户名）；为空时归属首个管理员
    auto_ingest_owner: str = ""
    # 多 worker 共享指标库（默认与注册表同目录 metrics.sqlite；":memory:" 关闭共享）
    metrics_db: str = ""

    # 存储与检索配置（.env 与环境变量均生效；环境变量优先）
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "docqa_chunks"
    docqa_registry: str = "data/registry.sqlite"
    use_query_rewrite: bool = True
    use_reranker: bool = False

    # 检索混合与切片/重排调参（默认与评估基线一致）
    hybrid_dense_weight: float = 0.6
    hybrid_sparse_weight: float = 0.4
    dense_top_n: int = 20
    rerank_top_n: int = 15
    # 仅在低置信度（top 向量分偏低或 top1/top2 差距过小）时触发 CrossEncoder，降低高置信查询延迟
    rerank_low_confidence: bool = True
    rerank_confidence_threshold: float = 0.45
    rerank_margin_threshold: float = 0.02
    excerpt_max_chars: int = 180
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # 邮箱重置密码（SMTP 未配置时只记录日志、不发送邮件）
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_starttls: bool = True
    public_base_url: str = ""

    # 上传/解析防护
    max_upload_bytes: int = 50 * 1024 * 1024
    max_pdf_pages: int = 600
    max_ingest_seconds: float = 300.0
    max_pending_uploads: int = 2
    upload_wait_timeout_seconds: float = 30.0

    # 正文页内嵌图 OCR 入库（与正文文本合并到同页块；默认关闭避免上传解析耗时）
    ocr_embedded_images: bool = False
    ocr_max_images_per_page: int = 2

    # 回答引用校验失败时自动重答一次（非流式 /ask；流式仅记录告警）
    grounding_retry: bool = True
    # Cookie 认证的写请求校验 Origin / Sec-Fetch-Site，防 CSRF
    csrf_protection: bool = True


settings = Settings()  # type: ignore[call-arg]
