import json
import logging
import time
from collections.abc import Iterator

import httpx

from config import settings
from metrics import metrics

logger = logging.getLogger("docqa.llm")

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """模型调用最终失败。"""


class LLMAuthError(LLMError):
    """API key 无效或无权限（不重试）。"""


def chat(prompt: str) -> str:
    payload = {
        "model": settings.deepseek_model,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"Authorization": f"Bearer {settings.deepseek_api_key}"}
    last_err: Exception | None = None

    for attempt in range(1, settings.max_retries + 1):
        start = time.perf_counter()
        try:
            resp = httpx.post(
                settings.base_url,
                headers=headers,
                json=payload,
                timeout=settings.timeout,
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            logger.warning("attempt %d/%d 网络异常: %s", attempt, settings.max_retries, exc)
        else:
            elapsed = time.perf_counter() - start
            if resp.status_code in (401, 403):
                raise LLMAuthError(f"API key 无效或无权限 (HTTP {resp.status_code})")
            if resp.status_code in RETRYABLE_STATUS:
                last_err = LLMError(f"HTTP {resp.status_code}")
                logger.warning(
                    "attempt %d/%d 可重试 HTTP %d elapsed=%.2fs",
                    attempt, settings.max_retries, resp.status_code, elapsed,
                )
            elif resp.status_code >= 400:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                try:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    logger.warning("响应解析失败 attempt=%d: %s", attempt, exc)
                    raise LLMError(f"响应解析失败: {exc}") from exc
                u = data.get("usage", {})
                logger.info(
                    "ok attempt=%d model=%s prompt_tokens=%d completion_tokens=%d elapsed=%.2fs",
                    attempt, data.get("model", settings.deepseek_model),
                    u.get("prompt_tokens", 0), u.get("completion_tokens", 0), elapsed,
                )
                metrics.record_llm(int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0), True)
                return content

        if attempt < settings.max_retries:
            wait = 2 ** (attempt - 1)
            logger.warning("retry in %ds", wait)
            time.sleep(wait)

    raise LLMError(f"调用失败，重试 {settings.max_retries} 次后放弃: {last_err}") from last_err


def chat_stream(prompt: str) -> Iterator[str]:
    payload = {
        "model": settings.deepseek_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Authorization": f"Bearer {settings.deepseek_api_key}"}
    start = time.perf_counter()
    usage: dict = {}

    try:
        with httpx.stream("POST", settings.base_url, headers=headers, json=payload, timeout=settings.timeout) as resp:
            if resp.status_code in (401, 403):
                raise LLMAuthError(f"API key 无效或无权限 (HTTP {resp.status_code})")
            if resp.status_code >= 400:
                resp.read()
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")

            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except (ValueError, TypeError) as exc:
                    raise LLMError("流式响应解析失败") from exc
                if not isinstance(chunk, dict):
                    raise LLMError("流式响应格式异常")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    if isinstance(delta, dict) and delta.get("content"):
                        yield delta["content"]
    except LLMError:
        raise
    except httpx.HTTPError as exc:
        logger.warning("stream network error: %s", exc)
        raise LLMError(f"流式调用网络异常: {exc}") from exc
    except Exception as exc:
        logger.exception("stream unexpected error")
        raise LLMError(f"流式调用异常: {exc}") from exc

    elapsed = time.perf_counter() - start
    logger.info(
        "stream ok model=%s prompt_tokens=%d completion_tokens=%d elapsed=%.2fs",
        settings.deepseek_model,
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        elapsed,
    )
    metrics.record_llm(
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
        True,
    )

