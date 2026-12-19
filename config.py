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
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docqa_chunks"
    docqa_registry: str = "data/registry.sqlite"
    use_query_rewrite: bool = True
    use_reranker: bool = False


settings = Settings()  # type: ignore[call-arg]
