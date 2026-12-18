from config import Settings


def test_settings_accepts_dotenv_storage_and_switch_fields(tmp_path, monkeypatch):
    for key in (
        "DEEPSEEK_API_KEY", "QDRANT_URL", "QDRANT_COLLECTION",
        "DOCQA_REGISTRY", "USE_QUERY_REWRITE", "USE_RERANKER",
    ):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DEEPSEEK_API_KEY=test-key",
                "QDRANT_URL=http://example:6333",
                "QDRANT_COLLECTION=custom_chunks",
                "DOCQA_REGISTRY=data/custom.sqlite",
                "USE_QUERY_REWRITE=0",
                "USE_RERANKER=1",
            ]
        ),
        encoding="utf-8",
    )
    s = Settings(_env_file=str(env_file))
    assert s.qdrant_url == "http://example:6333"
    assert s.qdrant_collection == "custom_chunks"
    assert s.docqa_registry == "data/custom.sqlite"
    assert s.use_query_rewrite is False
    assert s.use_reranker is True


def test_settings_defaults(monkeypatch):
    for key in (
        "QDRANT_URL", "QDRANT_COLLECTION", "DOCQA_REGISTRY",
        "USE_QUERY_REWRITE", "USE_RERANKER",
    ):
        monkeypatch.delenv(key, raising=False)
    s = Settings(_env_file=None, deepseek_api_key="test-key")
    assert s.qdrant_url == "http://localhost:6333"
    assert s.qdrant_collection == "docqa_chunks"
    assert s.docqa_registry == "data/registry.sqlite"
    assert s.use_query_rewrite is True
    assert s.use_reranker is False
