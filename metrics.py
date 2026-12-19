import re
import threading
import time

_PATTERNS = (
    (re.compile(r"^/documents/[^/]+/pages/\d+$"), "/documents/{doc_id}/pages/{page}"),
    (re.compile(r"^/documents/[^/]+/pages/\d+/images(?:/\d+)?$"), "/documents/{doc_id}/pages/{page}/images"),
    (re.compile(r"^/documents/[^/]+$"), "/documents/{doc_id}"),
    (re.compile(r"^/sessions/[^/]+/messages$"), "/sessions/{session_id}/messages"),
    (re.compile(r"^/sessions/[^/]+$"), "/sessions/{session_id}"),
)
DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
SLOW_REQUEST_SECONDS = 2.0


def normalize_path(path: str) -> str:
    for pattern, replacement in _PATTERNS:
        if pattern.match(path):
            return replacement
    return path


class Metrics:
    """进程内轻量指标（单 worker；/metrics 输出 Prometheus 文本，含直方图桶/慢请求/token 成本/失败计数）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._requests: dict[tuple[str, str, int], int] = {}
        self._duration_sum: dict[str, float] = {}
        self._duration_count: dict[str, int] = {}
        self._hist: dict[str, list[int]] = {}
        self._slow: dict[str, int] = {}
        self._llm_requests: dict[str, int] = {"ok": 0, "error": 0}
        self._llm_prompt_tokens = 0
        self._llm_completion_tokens = 0
        self._image_failures: dict[str, int] = {}

    def record(self, method: str, path: str, status: int, elapsed: float) -> None:
        p = normalize_path(path)
        with self._lock:
            key = (method, p, status)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._duration_sum[p] = self._duration_sum.get(p, 0.0) + elapsed
            self._duration_count[p] = self._duration_count.get(p, 0) + 1
            buckets = self._hist.setdefault(p, [0] * len(DURATION_BUCKETS))
            for i, bound in enumerate(DURATION_BUCKETS):
                if elapsed <= bound:
                    buckets[i] += 1
            if elapsed >= SLOW_REQUEST_SECONDS:
                self._slow[p] = self._slow.get(p, 0) + 1

    def record_llm(self, prompt_tokens: int, completion_tokens: int, ok: bool = True) -> None:
        with self._lock:
            self._llm_requests["ok" if ok else "error"] += 1
            self._llm_prompt_tokens += max(0, int(prompt_tokens))
            self._llm_completion_tokens += max(0, int(completion_tokens))

    def record_image_failure(self, kind: str = "extract") -> None:
        with self._lock:
            self._image_failures[kind] = self._image_failures.get(kind, 0) + 1

    def render(
        self,
        chunks: int,
        documents: int,
        sessions: int,
        entries: int = 0,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
    ) -> str:
        with self._lock:
            requests = dict(self._requests)
            dur_sum = dict(self._duration_sum)
            dur_count = dict(self._duration_count)
            hist = {k: list(v) for k, v in self._hist.items()}
            slow = dict(self._slow)
            llm_requests = dict(self._llm_requests)
            prompt_tokens = self._llm_prompt_tokens
            completion_tokens = self._llm_completion_tokens
            image_failures = dict(self._image_failures)
        lines = [
            "# HELP docqa_requests_total HTTP 请求计数",
            "# TYPE docqa_requests_total counter",
        ]
        for (method, path, status), count in sorted(requests.items()):
            lines.append(
                f'docqa_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
            )
        lines.extend(
            [
                "# HELP docqa_request_duration_seconds 请求耗时（summary + 直方图桶，可用于 histogram_quantile 分位）",
                "# TYPE docqa_request_duration_seconds summary",
            ]
        )
        for path in sorted(dur_sum):
            lines.append(f'docqa_request_duration_seconds_sum{{path="{path}"}} {dur_sum[path]:.6f}')
            lines.append(f'docqa_request_duration_seconds_count{{path="{path}"}} {dur_count[path]}')
        lines.append("# TYPE docqa_request_duration_seconds_bucket counter")
        for path in sorted(hist):
            for bound, count in zip(DURATION_BUCKETS, hist[path]):
                lines.append(
                    f'docqa_request_duration_seconds_bucket{{path="{path}",le="{bound}"}} {count}'
                )
            lines.append(
                f'docqa_request_duration_seconds_bucket{{path="{path}",le="+Inf"}} {dur_count.get(path, 0)}'
            )
        lines.extend(
            [
                "# HELP docqa_slow_requests_total 超过 2 秒的慢请求数",
                "# TYPE docqa_slow_requests_total counter",
            ]
        )
        for path in sorted(slow):
            lines.append(f'docqa_slow_requests_total{{path="{path}"}} {slow[path]}')
        lines.extend(
            [
                "# HELP docqa_chunks 当前内存索引页块数（不含条目父块）",
                "# TYPE docqa_chunks gauge",
                f"docqa_chunks {chunks}",
                "# HELP docqa_entries 当前内存索引条目父块数",
                "# TYPE docqa_entries gauge",
                f"docqa_entries {entries}",
                "# HELP docqa_documents 文档数",
                "# TYPE docqa_documents gauge",
                f"docqa_documents {documents}",
                "# HELP docqa_sessions 会话数",
                "# TYPE docqa_sessions gauge",
                f"docqa_sessions {sessions}",
                "# HELP docqa_llm_requests_total LLM 调用次数",
                "# TYPE docqa_llm_requests_total counter",
                f'docqa_llm_requests_total{{status="ok"}} {llm_requests.get("ok", 0)}',
                f'docqa_llm_requests_total{{status="error"}} {llm_requests.get("error", 0)}',
                "# HELP docqa_llm_prompt_tokens_total 累计 prompt tokens",
                "# TYPE docqa_llm_prompt_tokens_total counter",
                f"docqa_llm_prompt_tokens_total {prompt_tokens}",
                "# HELP docqa_llm_completion_tokens_total 累计 completion tokens",
                "# TYPE docqa_llm_completion_tokens_total counter",
                f"docqa_llm_completion_tokens_total {completion_tokens}",
                "# HELP docqa_llm_estimated_cost_usd_total 按配置单价估算的 LLM 成本（USD；未配单价则为 0）",
                "# TYPE docqa_llm_estimated_cost_usd_total counter",
                "docqa_llm_estimated_cost_usd_total "
                + f"{prompt_tokens / 1_000_000 * max(0.0, input_price_per_1m) + completion_tokens / 1_000_000 * max(0.0, output_price_per_1m):.6f}",
                "# HELP docqa_image_failures_total 图片提取失败计数",
                "# TYPE docqa_image_failures_total counter",
            ]
        )
        if image_failures:
            for kind, count in sorted(image_failures.items()):
                lines.append(f'docqa_image_failures_total{{kind="{kind}"}} {count}')
        else:
            lines.append('docqa_image_failures_total{kind="extract"} 0')
        lines.extend(
            [
                "# HELP docqa_uptime_seconds 进程运行秒数",
                "# TYPE docqa_uptime_seconds gauge",
                f"docqa_uptime_seconds {max(0.0, time.time() - self._started):.1f}",
            ]
        )
        return "\n".join(lines) + "\n"


metrics = Metrics()
