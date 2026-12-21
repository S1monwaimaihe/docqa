"""答案引用解析与来源可溯源校验（eval.py 与 app.py 共用）。"""

import re
from pathlib import Path

PAGE_RE = re.compile(r"第\s*(\d+(?:\s*[-–—、,，]\s*\d+)*)\s*页")
BRACKET_RE = re.compile(r"\[([^\[\]]*?)\]")
BRACKET_PAGE_RE = re.compile(r"^(.*?)\s*第\s*(\d+(?:\s*[-–—、,，]\s*\d+)*)\s*页\s*$")


def expand_page_numbers(raw: str) -> list[int]:
    cleaned = raw
    for sep in ("-", "–", "—", "、", ",", "，"):
        cleaned = cleaned.replace(sep, " ")
    nums = [int(x) for x in cleaned.split() if x.isdigit()]
    if len(nums) == 1:
        return [nums[0]]
    if len(nums) >= 2:
        start, end = min(nums[0], nums[-1]), max(nums[0], nums[-1])
        if end - start <= 200:
            return list(range(start, end + 1))
        return [start, end]
    return []


def cited_pages(answer: str) -> set[int]:
    pages: set[int] = set()
    for m in PAGE_RE.finditer(answer or ""):
        pages.update(expand_page_numbers(m.group(1)))
    return pages


def cited_refs(answer: str) -> list[tuple[str | None, int]]:
    """解析方括号引用（如 [anubis-xxx.pdf 第7页] / [第7-8页] / 复合分号引用）为 (文件名或 None, 页码)。"""
    refs: list[tuple[str | None, int]] = []
    for m in BRACKET_RE.finditer(answer or ""):
        inner = m.group(1).strip()
        for part in re.split(r"[;；\n]+", inner):
            pm = BRACKET_PAGE_RE.match(part.strip())
            if not pm:
                continue
            prefix = pm.group(1).strip().strip(":|：/")
            fname = prefix if prefix.lower().endswith(".pdf") else None
            for p in expand_page_numbers(pm.group(2)):
                refs.append((fname, p))
    return refs


def hit_pages(hit: dict) -> set[int]:
    raw = hit.get("pages") or ([hit.get("page")] if hit.get("page") else [])
    out: set[int] = set()
    for p in raw:
        try:
            if int(p):
                out.add(int(p))
        except (TypeError, ValueError):
            continue
    return out


def grounding_issues(answer: str, hits: list[dict]) -> list[str]:
    """检查答案中的引用是否能在检索来源中找到对应文件名与页码。"""
    issues: list[str] = []
    if not hits:
        return ["无检索来源可支撑引用"] if cited_pages(answer) else []
    hit_pages_by_file: dict[str, set[int]] = {}
    all_pages: set[int] = set()
    for h in hits:
        pages = hit_pages(h)
        all_pages |= pages
        fname = str(h.get("filename") or "").strip().lower()
        if fname:
            hit_pages_by_file.setdefault(fname, set()).update(pages)
    for ref_name, page in cited_refs(answer):
        if ref_name:
            key = Path(ref_name).name.lower()
            if key not in hit_pages_by_file:
                issues.append(f"引用文件名无来源支撑: {ref_name}")
            elif page not in hit_pages_by_file[key]:
                issues.append(f"引用页码不在该来源页范围内: {ref_name} 第{page}页")
        elif page not in all_pages:
            issues.append(f"引用页码无来源支撑: 第{page}页")
    for page in cited_pages(answer):
        if page not in all_pages:
            msg = f"引用页码不在检索来源中: 第{page}页"
            if msg not in issues:
                issues.append(msg)
    return issues
