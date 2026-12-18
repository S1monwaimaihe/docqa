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

    # 存储与检索配置（.env 与环境变量均生效；环境变量优先）
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docqa_chunks"
    docqa_registry: str = "data/registry.sqlite"
    use_query_rewrite: bool = True
    use_reranker: bool = False


settings = Settings()  # type: ignore[call-arg]
