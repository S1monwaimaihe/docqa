import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from proclock import cross_process_lock

logger = logging.getLogger("docqa.metrics")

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
    """轻量指标（默认进程内；attach_shared 后按 worker 快照写入共享 SQLite，由 /metrics 聚合多 worker）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._shared_conn: sqlite3.Connection | None = None
        self._shared_worker = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._shared_persist_error_logged = False
        self._requests: dict[tuple[str, str, int], int] = {}
        self._duration_sum: dict[str, float] = {}
        self._duration_count: dict[str, int] = {}
        self._hist: dict[str, list[int]] = {}
        self._slow: dict[str, int] = {}
        self._llm_requests: dict[str, int] = {"ok": 0, "error": 0}
        self._llm_prompt_tokens = 0
        self._llm_completion_tokens = 0
        self._daily_date = time.strftime("%Y-%m-%d", time.gmtime())
        self._daily_prompt_tokens = 0
        self._daily_completion_tokens = 0
        self._daily_calls = 0
        self._image_failures: dict[str, int] = {}
        self._watcher_ingested = 0
        self._watcher_errors = 0

    def attach_shared(self, path: str | None) -> None:
        """启用跨进程指标聚合；path 为空 / :memory: 时保持进程内统计。"""
        with self._lock:
            if self._shared_conn is not None:
                try:
                    self._shared_conn.close()
                except sqlite3.Error:
                    pass
                self._shared_conn = None
            if not path or path == ":memory:":
                return
            try:
                p = Path(path)
                p.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(p), timeout=5, check_same_thread=False)
                try:
                    with cross_process_lock(f"{p}.init"):
                        conn.execute("PRAGMA busy_timeout=3000")
                        try:
                            conn.execute("PRAGMA journal_mode=WAL")
                        except sqlite3.Error:
                            pass
                        conn.execute(
                            """CREATE TABLE IF NOT EXISTS metrics_snapshots (
                                worker_id TEXT PRIMARY KEY,
                                updated_at REAL NOT NULL,
                                data TEXT NOT NULL
                            )"""
                        )
                        conn.execute(
                            """CREATE TABLE IF NOT EXISTS llm_daily_usage (
                                day TEXT PRIMARY KEY,
                                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                                completion_tokens INTEGER NOT NULL DEFAULT 0,
                                calls INTEGER NOT NULL DEFAULT 0,
                                updated_at REAL NOT NULL
                            )"""
                        )
                        conn.commit()
                except Exception:
                    conn.close()
                    raise
                self._shared_conn = conn
                self._persist_locked()
            except (sqlite3.Error, TimeoutError) as exc:
                logger.warning("初始化共享指标库失败，回退进程内统计: %s", exc)
                self._shared_conn = None

    def close_shared(self) -> None:
        with self._lock:
            conn = self._shared_conn
            if conn is None:
                return
            try:
                conn.execute("DELETE FROM metrics_snapshots WHERE worker_id = ?", (self._shared_worker,))
                conn.commit()
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass
            self._shared_conn = None

    def _snapshot_locked(self) -> dict:
        return {
            "requests": [[m, p, s, c] for (m, p, s), c in self._requests.items()],
            "duration_sum": dict(self._duration_sum),
            "duration_count": dict(self._duration_count),
            "hist": {k: list(v) for k, v in self._hist.items()},
            "slow": dict(self._slow),
            "llm_requests": dict(self._llm_requests),
            "llm_prompt_tokens": self._llm_prompt_tokens,
            "llm_completion_tokens": self._llm_completion_tokens,
            "image_failures": dict(self._image_failures),
            "watcher_ingested": self._watcher_ingested,
            "watcher_errors": self._watcher_errors,
            "started": self._started,
        }

    def _persist_locked(self) -> None:
        conn = self._shared_conn
        if conn is None:
            return
        now = time.time()
        try:
            conn.execute(
                """INSERT INTO metrics_snapshots(worker_id, updated_at, data) VALUES (?,?,?)
                   ON CONFLICT(worker_id) DO UPDATE SET updated_at=excluded.updated_at, data=excluded.data""",
                (self._shared_worker, now, json.dumps(self._snapshot_locked(), ensure_ascii=False)),
            )
            conn.commit()
        except sqlite3.Error as exc:
            if not self._shared_persist_error_logged:
                self._shared_persist_error_logged = True
                logger.warning("写入共享指标失败（后续同类错误静默）: %s", exc)

    def _merged_snapshot_locked(self) -> dict:
        snap = self._snapshot_locked()
        merged: dict[str, Any] = {
            "requests": {tuple(r[:3]): int(r[3]) for r in snap["requests"]},
            "duration_sum": dict(snap["duration_sum"]),
            "duration_count": dict(snap["duration_count"]),
            "hist": {k: list(v) for k, v in snap["hist"].items()},
            "slow": dict(snap["slow"]),
            "llm_requests": {"ok": 0, "error": 0, **snap["llm_requests"]},
            "llm_prompt_tokens": int(snap["llm_prompt_tokens"]),
            "llm_completion_tokens": int(snap["llm_completion_tokens"]),
            "image_failures": dict(snap["image_failures"]),
            "watcher_ingested": int(snap["watcher_ingested"]),
            "watcher_errors": int(snap["watcher_errors"]),
        }
        conn = self._shared_conn
        if conn is None:
            return {**snap, **merged}
        try:
            cutoff = time.time() - 300
            rows = conn.execute(
                "SELECT worker_id, data FROM metrics_snapshots WHERE updated_at >= ? AND worker_id != ?",
                (cutoff, self._shared_worker),
            ).fetchall()
            conn.execute("DELETE FROM metrics_snapshots WHERE updated_at < ?", (time.time() - 3600,))
            conn.commit()
        except sqlite3.Error:
            return {**snap, **merged}
        for _, raw in rows:
            try:
                other = json.loads(raw)
            except Exception:
                continue
            for m, p, st, count in other.get("requests", []):
                key = (str(m), str(p), int(st))
                merged["requests"][key] = merged["requests"].get(key, 0) + int(count)
            for p, val in (other.get("duration_sum") or {}).items():
                merged["duration_sum"][p] = merged["duration_sum"].get(p, 0.0) + float(val)
            for p, val in (other.get("duration_count") or {}).items():
                merged["duration_count"][p] = merged["duration_count"].get(p, 0) + int(val)
            for p, buckets in (other.get("hist") or {}).items():
                target = merged["hist"].setdefault(p, [0] * len(DURATION_BUCKETS))
                for i, val in enumerate(buckets[: len(target)]):
                    target[i] += int(val)
            for p, val in (other.get("slow") or {}).items():
                merged["slow"][p] = merged["slow"].get(p, 0) + int(val)
            for st, val in (other.get("llm_requests") or {}).items():
                merged["llm_requests"][st] = merged["llm_requests"].get(st, 0) + int(val)
            merged["llm_prompt_tokens"] += int(other.get("llm_prompt_tokens", 0))
            merged["llm_completion_tokens"] += int(other.get("llm_completion_tokens", 0))
            for kind, val in (other.get("image_failures") or {}).items():
                merged["image_failures"][kind] = merged["image_failures"].get(kind, 0) + int(val)
            merged["watcher_ingested"] += int(other.get("watcher_ingested", 0))
            merged["watcher_errors"] += int(other.get("watcher_errors", 0))
        return {**snap, **merged}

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
            self._persist_locked()

    def _roll_daily_locked(self) -> str:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        if day != self._daily_date:
            self._daily_date = day
            self._daily_prompt_tokens = 0
            self._daily_completion_tokens = 0
            self._daily_calls = 0
        return day

    def record_llm(self, prompt_tokens: int, completion_tokens: int, ok: bool = True) -> None:
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        with self._lock:
            self._llm_requests["ok" if ok else "error"] += 1
            self._llm_prompt_tokens += pt
            self._llm_completion_tokens += ct
            day = self._roll_daily_locked()
            self._daily_prompt_tokens += pt
            self._daily_completion_tokens += ct
            self._daily_calls += 1
            conn = self._shared_conn
            if conn is not None:
                try:
                    conn.execute(
                        """INSERT INTO llm_daily_usage(day, prompt_tokens, completion_tokens, calls, updated_at)
                           VALUES (?,?,?,?,?)
                           ON CONFLICT(day) DO UPDATE SET
                             prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                             completion_tokens = completion_tokens + excluded.completion_tokens,
                             calls = calls + 1,
                             updated_at = excluded.updated_at""",
                        (day, pt, ct, 1, time.time()),
                    )
                    conn.commit()
                except sqlite3.Error as exc:
                    if not self._shared_persist_error_logged:
                        self._shared_persist_error_logged = True
                        logger.warning("写入每日 LLM 用量失败（后续同类错误静默）: %s", exc)
            self._persist_locked()

    def daily_llm_usage(self) -> dict[str, Any]:
        """返回当日（UTC）全局 LLM 用量：{date, prompt_tokens, completion_tokens, calls}。"""
        with self._lock:
            day = self._roll_daily_locked()
            conn = self._shared_conn
            if conn is not None:
                try:
                    row = conn.execute(
                        "SELECT prompt_tokens, completion_tokens, calls FROM llm_daily_usage WHERE day = ?",
                        (day,),
                    ).fetchone()
                    if row is not None:
                        return {
                            "date": day,
                            "prompt_tokens": int(row[0] or 0),
                            "completion_tokens": int(row[1] or 0),
                            "calls": int(row[2] or 0),
                        }
                except sqlite3.Error:
                    pass
            return {
                "date": day,
                "prompt_tokens": self._daily_prompt_tokens,
                "completion_tokens": self._daily_completion_tokens,
                "calls": self._daily_calls,
            }

    def record_image_failure(self, kind: str = "extract") -> None:
        with self._lock:
            self._image_failures[kind] = self._image_failures.get(kind, 0) + 1
            self._persist_locked()

    def record_watcher(self, error: bool = False) -> None:
        with self._lock:
            if error:
                self._watcher_errors += 1
            else:
                self._watcher_ingested += 1
            self._persist_locked()

    def render(
        self,
        chunks: int,
        documents: int,
        sessions: int,
        entries: int = 0,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
        storage_ready: float = 1.0,
        disk_free_bytes: int | None = None,
        disk_total_bytes: int | None = None,
    ) -> str:
        with self._lock:
            snap = self._merged_snapshot_locked()
        requests = snap["requests"]
        dur_sum = snap["duration_sum"]
        dur_count = snap["duration_count"]
        hist = snap["hist"]
        slow = snap["slow"]
        llm_requests = snap["llm_requests"]
        prompt_tokens = snap["llm_prompt_tokens"]
        completion_tokens = snap["llm_completion_tokens"]
        image_failures = snap["image_failures"]
        watcher_ingested = snap["watcher_ingested"]
        watcher_errors = snap["watcher_errors"]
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
                "# HELP docqa_watcher_ingested_total 上传目录自动入库成功数",
                "# TYPE docqa_watcher_ingested_total counter",
                f"docqa_watcher_ingested_total {watcher_ingested}",
                "# HELP docqa_watcher_errors_total 上传目录自动入库失败数",
                "# TYPE docqa_watcher_errors_total counter",
                f"docqa_watcher_errors_total {watcher_errors}",
                "# HELP docqa_uptime_seconds 进程运行秒数",
                "# TYPE docqa_uptime_seconds gauge",
                f"docqa_uptime_seconds {max(0.0, time.time() - self._started):.1f}",
                "# HELP docqa_storage_ready 存储（Qdrant + SQLite）就绪状态（1 就绪 / 0 异常）",
                "# TYPE docqa_storage_ready gauge",
                f"docqa_storage_ready {1.0 if storage_ready else 0.0}",
                "# HELP docqa_storage_disk_free_bytes 存储所在磁盘可用字节数",
                "# TYPE docqa_storage_disk_free_bytes gauge",
            ]
        )
        if disk_free_bytes is not None:
            lines.append(f"docqa_storage_disk_free_bytes {max(0, int(disk_free_bytes))}")
        else:
            lines.append("docqa_storage_disk_free_bytes 0")
        lines.extend(
            [
                "# HELP docqa_storage_disk_total_bytes 存储所在磁盘总字节数",
                "# TYPE docqa_storage_disk_total_bytes gauge",
            ]
        )
        if disk_total_bytes is not None:
            lines.append(f"docqa_storage_disk_total_bytes {max(0, int(disk_total_bytes))}")
        else:
            lines.append("docqa_storage_disk_total_bytes 0")
        if disk_free_bytes is not None and disk_total_bytes:
            ratio = max(0.0, min(1.0, disk_free_bytes / disk_total_bytes))
            lines.extend(
                [
                    "# HELP docqa_storage_disk_free_ratio 存储磁盘可用空间占比（0-1）",
                    "# TYPE docqa_storage_disk_free_ratio gauge",
                    f"docqa_storage_disk_free_ratio {ratio:.6f}",
                ]
            )
        return "\n".join(lines) + "\n"


metrics = Metrics()
