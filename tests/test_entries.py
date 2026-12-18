from entries import entry_payload, entry_point_id, group_entries


def test_group_entries_merges_pages_and_keeps_page_texts():
    chunks = [
        {"id": "toc", "doc_id": "d1", "filename": "a.pdf", "page": 2, "kind": "toc", "text": "战术目录", "codes": ["CT-001"]},
        {
            "id": "p13", "doc_id": "d1", "filename": "a.pdf", "page": 13, "kind": "detail",
            "text": "CT-007 第一时间清点 / 中路 / C9 中出(丢桥烟)-131\n原始笔记 ↗ 资料 1 ↗\n中路展开时，B门同步行动。\n原站战术图 1 / 2  ·  按来源顺序排列\nBOSHGG  /  Anubis  /  CT 防守方 13 / 201",
            "codes": ["CT-007"],
        },
        {
            "id": "p14", "doc_id": "d1", "filename": "a.pdf", "page": 14, "kind": "detail",
            "text": "CT-007 第一时间清点 / 中路 / C9 中出(丢桥烟)-131\n续\n原始笔记 ↗\n原站战术图 2 / 2  ·  按来源顺序排列\nBOSHGG  /  Anubis  /  CT 防守方 14 / 201",
            "codes": ["CT-007"],
        },
        {
            "id": "p8", "doc_id": "d1", "filename": "a.pdf", "page": 8, "kind": "detail",
            "text": "CT-002 手枪局 / 重A架构-212\n原始笔记 ↗\n喷泉位购买道具。\n原站战术图 1 / 1",
            "codes": ["CT-002"],
        },
    ]
    entries = group_entries(chunks)
    assert [e["code"] for e in entries] == ["CT-002", "CT-007"]
    e7 = entries[1]
    assert e7["pages"] == [13, 14]
    assert e7["title"].startswith("CT-007 第一时间清点 / 中路")
    assert "[第13页] CT-007" in e7["text"] and "[第14页]" in e7["text"]
    assert "续" in e7["text"]
    # 条目父块去掉资料链接噪声与续页重复标题，压缩并去重页脚，但保留原站战术图顺序与 BOSHGG 信息
    assert "原始笔记" not in e7["text"] and "资料 1" not in e7["text"]
    assert e7["text"].count("原站战术图共 2 张 · 按来源顺序排列") == 1
    assert "原站战术图 1/2" not in e7["text"]
    assert e7["text"].count("CT-007 第一时间清点 / 中路 / C9 中出(丢桥烟)-131") == 1
    assert e7["text"].count("BOSHGG / Anubis / CT 防守方") == 1
    assert " / 201" not in e7["text"] and " 14 / " not in e7["text"]
    assert e7["page_texts"]["13"].startswith("CT-007") and e7["page_texts"]["14"].startswith("CT-007")

    payload = entry_payload({"id": "d1", "filename": "a.pdf"}, e7)
    assert payload["kind"] == "entry"
    assert payload["pages"] == [13, 14]
    assert payload["entry_code"] == "CT-007"
    assert payload["codes"] == ["CT-007"]
    assert payload["page_texts"]["14"].startswith("CT-007")
    assert entry_point_id("d1", "CT-007") == entry_point_id("d1", "CT-007")
    assert entry_point_id("d1", "CT-007") != entry_point_id("d1", "CT-002")
