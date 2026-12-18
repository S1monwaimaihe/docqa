import re
import uuid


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


def _clean_lines(text: str) -> list[str]:
    lines: list[str] = []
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
        lines.append(line)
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
        parts: list[str] = []
        for c in pages:
            fresh: list[str] = []
            for line in _clean_lines(c.get("text", "")):
                if line != "续" and line in seen_lines:
                    continue
                seen_lines.add(line)
                fresh.append(line)
            if fresh:
                parts.append(f"[第{c['page']}页]\n" + "\n".join(fresh))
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
