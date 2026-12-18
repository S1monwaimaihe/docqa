import pytest

from conversation import ConversationStore


def test_session_crud_and_turn():
    cs = ConversationStore(":memory:")
    s = cs.create_session()
    assert s["title"] == "新对话"
    assert cs.get_session(s["id"])["id"] == s["id"]
    assert cs.list_messages(s["id"]) == []

    sources = [{"page": 7, "filename": "a.pdf", "score": 1.1, "doc_id": "anubis"}]
    user, assistant = cs.add_turn(
        s["id"],
        "  CT-001 的\n战术名称是什么？",
        "Navi清A外-41 [a.pdf 第7页]",
        rewritten_query="CT-001 的战术名称是什么？",
        doc_id="anubis",
        sources=sources,
    )
    assert user["role"] == "user" and user["rewritten_query"] == "CT-001 的战术名称是什么？"
    assert assistant["role"] == "assistant" and assistant["sources"] == sources
    after = cs.get_session(s["id"])
    assert after["title"] == "CT-001 的 战术名称是什么？"
    assert after["updated_at"] >= s["updated_at"]

    cs.add_turn(s["id"], "它属于哪一方？", "CT 防守方 [a.pdf 第7页]", rewritten_query="CT-001 属于哪一方？", doc_id="anubis", sources=[])
    msgs = cs.list_messages(s["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert cs.recent_history(s["id"]) == [
        {"role": "user", "content": "  CT-001 的\n战术名称是什么？"},
        {"role": "assistant", "content": "Navi清A外-41 [a.pdf 第7页]"},
        {"role": "user", "content": "它属于哪一方？"},
        {"role": "assistant", "content": "CT 防守方 [a.pdf 第7页]"},
    ]
    assert len(cs.recent_history(s["id"], max_messages=2)) == 2
    assert cs.recent_history(s["id"], max_messages=2)[0]["content"] == "它属于哪一方？"

    assert cs.list_sessions()[0]["id"] == s["id"]
    assert cs.delete_session(s["id"]) is True
    assert cs.get_session(s["id"]) is None
    assert cs.list_messages(s["id"]) == []
    assert cs.delete_session(s["id"]) is False


def test_rename_session():
    cs = ConversationStore(":memory:")
    s = cs.create_session()
    renamed = cs.rename_session(s["id"], "  我的   会话  ")
    assert renamed["title"] == "我的 会话"
    assert cs.get_session(s["id"])["title"] == "我的 会话"
    long_title = "标" * 80
    assert len(cs.rename_session(s["id"], long_title)["title"]) == 60
    assert cs.rename_session("missing", "标题") is None
    with pytest.raises(ValueError):
        cs.rename_session(s["id"], "   ")
    assert cs.ping() is True


def test_add_turn_unknown_session_raises():
    cs = ConversationStore(":memory:")
    with pytest.raises(KeyError):
        cs.add_turn("missing", "q", "a")


def test_title_truncated_and_multiple_sessions_order():
    cs = ConversationStore(":memory:")
    s1 = cs.create_session("自定义标题")
    s2 = cs.create_session()
    cs.add_turn(s1["id"], "q", "a")
    assert cs.get_session(s1["id"])["title"] == "自定义标题"
    cs.add_turn(s2["id"], "这是一个超过二十四个字符的很长很长很长的问题标题用于测试截断", "a")
    assert cs.get_session(s2["id"])["title"].endswith("…")
    assert len(cs.get_session(s2["id"])["title"]) == 25
    assert [x["id"] for x in cs.list_sessions()] == [s2["id"], s1["id"]]
