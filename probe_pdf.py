import sys

from pypdf import PdfReader

path = sys.argv[1]
reader = PdfReader(path)
n = len(reader.pages)
print(f"页数: {n}")

total = 0
empty_pages = []
for i, page in enumerate(reader.pages, 1):
    text = (page.extract_text() or "").strip()
    total += len(text)
    if len(text) < 20:
        empty_pages.append(i)
    if i <= 5 or i == n:
        print(f"第{i}页 字符数={len(text)} 开头={text[:50]!r}")

avg = total // max(n, 1)
print(f"总字符数={total} 平均每页={avg}")
print(f"疑似无文字页({len(empty_pages)}页): {empty_pages[:30]}")
