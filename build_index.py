import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF = "data/anubis-CT&T-20261216.pdf"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
OUT_DIR = Path("data")


def classify_page(text: str) -> str:
    """给页块打类型标签：cover 封面 / toc 目录 / section 分区扉页 / detail 正文页。"""
    if "CS2 TACTICAL LIBRARY" in text:
        return "cover"
    if text.lstrip().startswith("战术目录"):
        return "toc"
    if "个内容条目" in text and ("防守方" in text or "进攻方" in text):
        return "section"
    return "detail"


def main() -> None:
    reader = PdfReader(PDF)
    chunks = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append({"page": i, "text": text, "kind": classify_page(text)})
    print(f"共 {len(chunks)} 个页级块")
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print("页块类型统计:", kinds)

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "index.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(OUT_DIR / "embeddings.npy", vectors)
    print(f"已写入 data/index.json 和 data/embeddings.npy，向量形状 {vectors.shape}")


main()
