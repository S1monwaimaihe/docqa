import re

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
EMBED_DIM = 512
RERANK_MODEL = "BAAI/bge-reranker-base"
INDEX_SCHEMA_VERSION = 1
ID_RE = re.compile(r"(?:CT|T)-\d{3}")
