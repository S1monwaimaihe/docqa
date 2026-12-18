import httpx
import pytest

import llm
from config import settings


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


def ok_payload(content="pong"):
    return {
        "model": "deepseek-flash",
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def test_chat_success(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(kwargs)
        return FakeResponse(200, ok_payload("pong"))

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    assert llm.chat("ping") == "pong"
    assert len(calls) == 1
    assert calls[0]["json"]["messages"][0]["content"] == "ping"


def test_chat_auth_error_does_not_retry(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return FakeResponse(401)

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(settings, "max_retries", 3)
    with pytest.raises(llm.LLMAuthError):
        llm.chat("ping")
    assert len(calls) == 1


def test_chat_non_retryable_400(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return FakeResponse(400, text="bad request")

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(settings, "max_retries", 3)
    with pytest.raises(llm.LLMError):
        llm.chat("ping")
    assert len(calls) == 1


def test_chat_retries_5xx_then_succeeds(monkeypatch):
    responses = [
        FakeResponse(500, text="err"),
        FakeResponse(503, text="err"),
        FakeResponse(200, ok_payload("ok")),
    ]
    calls, sleeps = [], []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(settings, "max_retries", 3)

    assert llm.chat("ping") == "ok"
    assert len(calls) == 3
    assert sleeps == [1, 2]


def test_chat_gives_up_after_max_retries(monkeypatch):
    calls, sleeps = [], []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return FakeResponse(500, text="err")

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(settings, "max_retries", 2)

    with pytest.raises(llm.LLMError, match="重试 2 次后放弃"):
        llm.chat("ping")
    assert len(calls) == 2
    assert sleeps == [1]


def test_chat_timeout_retries(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(settings, "max_retries", 2)

    with pytest.raises(llm.LLMError):
        llm.chat("ping")
    assert len(calls) == 2


class FakeStream:
    def __init__(self, status_code=200, lines=None, text=""):
        self.status_code = status_code
        self._lines = lines or []
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        yield from self._lines

    def read(self):
        return self.text.encode("utf-8")


def test_chat_stream_yields_deltas(monkeypatch):
    lines = [
        'data: {"choices":[{"delta":{"content":"非"}}]}',
        'data: {"choices":[{"delta":{"content":"预瞄"}}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":2}}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: FakeStream(200, lines))
    assert list(llm.chat_stream("q")) == ["非", "预瞄"]


def test_chat_stream_auth_error(monkeypatch):
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: FakeStream(401, text="unauthorized"))
    with pytest.raises(llm.LLMAuthError):
        list(llm.chat_stream("q"))


class ErrorMidStream(FakeStream):
    def iter_lines(self):
        yield 'data: {"choices":[{"delta":{"content":"半"}}]}'
        raise httpx.ReadError("broken pipe")


def test_chat_stream_network_error_becomes_llm_error(monkeypatch):
    def boom(*args, **kwargs):
        raise httpx.ConnectTimeout("connect timeout")

    monkeypatch.setattr(llm.httpx, "stream", boom)
    with pytest.raises(llm.LLMError, match="网络异常"):
        list(llm.chat_stream("q"))


def test_chat_stream_midstream_network_error_becomes_llm_error(monkeypatch):
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: ErrorMidStream(200))

    it = llm.chat_stream("q")
    assert next(it) == "半"
    with pytest.raises(llm.LLMError, match="网络异常"):
        next(it)


def test_chat_stream_bad_json_becomes_llm_error(monkeypatch):
    lines = ["data: not-a-json"]
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: FakeStream(200, lines))
    with pytest.raises(llm.LLMError, match="解析失败"):
        list(llm.chat_stream("q"))


def test_chat_stream_non_dict_chunk_becomes_llm_error(monkeypatch):
    lines = ["data: []"]
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: FakeStream(200, lines))
    with pytest.raises(llm.LLMError, match="格式异常"):
        list(llm.chat_stream("q"))


def test_chat_stream_ignores_missing_delta_fields(monkeypatch):
    lines = [
        'data: {"choices":[{"delta":{}}]}',
        'data: {"choices":[]}',
        'data: {"choices":[{"delta":{"content":"好"}}]}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(llm.httpx, "stream", lambda *a, **k: FakeStream(200, lines))
    assert list(llm.chat_stream("q")) == ["好"]


def test_chat_malformed_response_becomes_llm_error(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: FakeResponse(200, {"choices": []}))
    monkeypatch.setattr(settings, "max_retries", 1)
    with pytest.raises(llm.LLMError, match="响应解析失败"):
        llm.chat("q")
