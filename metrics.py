import re
import threading
import time

_PATTERNS = (
    (re.compile(r"^/documents/[^/]+/pages/\d+$"), "/documents/{doc_id}/pages/{page}"),
    (re.compile(r"^/documents/[^/]+$"), "/documents/{doc_id}"),
    (re.compile(r"^/sessions/[^/]+/messages$"), "/sessions/{session_id}/messages"),
    (re.compile(r"^/sessions/[^/]+$"), "/sessions/{session_id}"),
)


def normalize_path(path: str) -> str:
    for pattern, replacement in _PATTERNS:
        if pattern.match(path):
            return replacement
    return path


class Metrics:
    """进程内轻量指标（单 worker；/metrics 输出 Prometheus 文本）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._requests: dict[tuple[str, str, int], int] = {}
        self._duration_sum: dict[str, float] = {}
        self._duration_count: dict[str, int] = {}

    def record(self, method: str, path: str, status: int, elapsed: float) -> None:
        p = normalize_path(path)
        with self._lock:
            key = (method, p, status)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._duration_sum[p] = self._duration_sum.get(p, 0.0) + elapsed
            self._duration_count[p] = self._duration_count.get(p, 0) + 1

    def render(self, chunks: int, documents: int, sessions: int) -> str:
        with self._lock:
            requests = dict(self._requests)
            dur_sum = dict(self._duration_sum)
            dur_count = dict(self._duration_count)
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
                "# HELP docqa_request_duration_seconds 请求耗时",
                "# TYPE docqa_request_duration_seconds summary",
            ]
        )
        for path in sorted(dur_sum):
            lines.append(f'docqa_request_duration_seconds_sum{{path="{path}"}} {dur_sum[path]:.6f}')
            lines.append(f'docqa_request_duration_seconds_count{{path="{path}"}} {dur_count[path]}')
        lines.extend(
            [
                "# HELP docqa_chunks 当前内存索引页块数",
                "# TYPE docqa_chunks gauge",
                f"docqa_chunks {chunks}",
                "# HELP docqa_documents 文档数",
                "# TYPE docqa_documents gauge",
                f"docqa_documents {documents}",
                "# HELP docqa_sessions 会话数",
                "# TYPE docqa_sessions gauge",
                f"docqa_sessions {sessions}",
                "# HELP docqa_uptime_seconds 进程运行秒数",
                "# TYPE docqa_uptime_seconds gauge",
                f"docqa_uptime_seconds {max(0.0, time.time() - self._started):.1f}",
            ]
        )
        return "\n".join(lines) + "\n"


metrics = Metrics()
