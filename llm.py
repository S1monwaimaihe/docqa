import logging
import time

import httpx

from config import settings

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
                data = resp.json()
                u = data.get("usage", {})
                logger.info(
                    "ok attempt=%d model=%s prompt_tokens=%d completion_tokens=%d elapsed=%.2fs",
                    attempt, data.get("model", settings.deepseek_model),
                    u.get("prompt_tokens", 0), u.get("completion_tokens", 0), elapsed,
                )
                return data["choices"][0]["message"]["content"]

        if attempt < settings.max_retries:
            wait = 2 ** (attempt - 1)
            logger.warning("retry in %ds", wait)
            time.sleep(wait)

    raise LLMError(f"调用失败，重试 {settings.max_retries} 次后放弃: {last_err}") from last_err
