import logging
import re
import uuid

logger = logging.getLogger("docqa.entries")

# 条目切块文本/规则变更时递增；与 index_meta.entry_schema_version 对比
ENTRY_SCHEMA_VERSION = 1


def entry_schema_current(store) -> bool:
    stored = store.get_index_meta("entry_schema_version")
    if stored == str(ENTRY_SCHEMA_VERSION):
        return True
    if stored is None and hasattr(store, "list_documents") and not store.list_documents():
        return True
    logger.warning(
        "条目父块版本不一致（索引=%r / 当前=%r），请运行 `uv run python build_index.py --rebuild-entries` 重建条目父块",
        stored,
        ENTRY_SCHEMA_VERSION,
    )
    return False


def entry_point_id(doc_id: str, code: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docqa:entry:{doc_id}:{code}"))


def _sort_code(code: str) -> tuple[int, int]:
    m = re.match(r"(CT|T)-(\d+)", code.upper())
    if not m:
        return (9, 0)
    return (0 if m.group(1) == "CT" else 1, int(m.group(2)))


def _extract_title(text: str, code: str) -> str:
    parts: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if "原始笔记" in clean or "原站战术图" in clean or clean.startswith("BOSHGG") or clean == "续":
            break
        parts.append(clean)
        if len(parts) >= 3:
            break
    return (" / ".join(parts) or code)[:160]


NOISE_PREFIXES = ("原始笔记",)


def _normalize_footer(line: str) -> str:
    """页脚 `BOSHGG / Anubis / CT 防守方 7 / 201` → `BOSHGG / Anubis / CT 防守方`。"""
    parts = [p.strip() for p in line.split("/") if p.strip()]
    parts = [p for p in parts if not re.fullmatch(r"\d+", p)]
    if parts:
        parts[-1] = re.sub(r"\s+\d+$", "", parts[-1]).strip()
    return " / ".join(parts)


def _clean_lines(text: str) -> list[tuple[str, str]]:
    """返回 (清理/压缩后的行, 类型)；类型: footer / order / text。"""
    lines: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(NOISE_PREFIXES):
            continue
        if re.fullmatch(r"(?:资料\s*\d+\s*↗?\s*)+", line):
            continue
        if re.fullmatch(r"\d+\s*/\s*\d+", line):
            continue
        if line.startswith("BOSHGG"):
            lines.append((_normalize_footer(line), "footer"))
            continue
        m = re.match(r"^原站战术图\s*(\d+)\s*/\s*(\d+)\s*[·•]\s*(.+)$", line)
        if m:
            lines.append((f"原站战术图共 {m.group(2)} 张 · {m.group(3).strip()}", "order"))
            continue
        lines.append((line, "text"))
    return lines


def group_entries(chunks: list[dict]) -> list[dict]:
    """把同一编号的多页 detail 块合并为条目级父块（含每页原文与页码）。"""
    groups: dict[str, list[dict]] = {}
    for chunk in chunks:
        if chunk.get("kind") != "detail":
            continue
        codes = chunk.get("codes") or []
        if not codes:
            continue
        code = str(codes[0]).upper()
        groups.setdefault(code, []).append(chunk)

    entries: list[dict] = []
    for code in sorted(groups, key=_sort_code):
        pages = sorted(groups[code], key=lambda c: int(c.get("page", 0)))
        page_texts = {str(c["page"]): c.get("text", "") for c in pages}
        page_nums = [int(c["page"]) for c in pages]
        seen_lines: set[str] = set()
        footer_emitted = False
        order_emitted = False
        parts: list[str] = []
        for c in pages:
            fresh: list[str] = []
            for line, kind in _clean_lines(c.get("text", "")):
                if kind == "footer":
                    if footer_emitted:
                        continue
                    footer_emitted = True
                elif kind == "order":
                    if order_emitted:
                        continue
                    order_emitted = True
                if line != "续" and line in seen_lines:
                    continue
                seen_lines.add(line)
                fresh.append(line)
            if fresh:
                parts.append(f"[第{c['page']}页] {fresh[0]}" + ("\n" + "\n".join(fresh[1:]) if len(fresh) > 1 else ""))
        text = "\n".join(parts)
        entries.append(
            {
                "code": code,
                "title": _extract_title(pages[0].get("text", ""), code),
                "pages": page_nums,
                "text": text,
                "page_texts": page_texts,
            }
        )
    return entries


def entry_payload(doc: dict, entry: dict) -> dict:
    return {
        "doc_id": doc["id"],
        "filename": doc["filename"],
        "page": entry["pages"][0],
        "pages": entry["pages"],
        "kind": "entry",
        "entry_code": entry["code"],
        "entry_title": entry["title"],
        "text": entry["text"],
        "page_texts": entry["page_texts"],
        "codes": [entry["code"]],
    }
