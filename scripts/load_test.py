"""轻量并发压测脚本（仅标准库）：统计 QPS、延迟分位与错误率。

示例：
  uv run python scripts/load_test.py --base-url http://127.0.0.1:8000 \\
      --path /health --concurrency 32 --duration 10
  uv run python scripts/load_test.py --path /metrics --concurrency 8 --count 200
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any


def percentile(sorted_values: list[float], pct: float) -> float:
    """线性插值分位数（输入需已升序）。"""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(float(sorted_values[0]), 2)
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return round(float(sorted_values[f]), 2)
    return round(float(sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)), 2)


def summarize(
    latencies_ms: list[float],
    statuses: list[int | str],
    wall_s: float,
    error_samples: list[str] | None = None,
) -> dict[str, Any]:
    ordered = sorted(float(x) for x in latencies_ms)
    total = len(statuses)
    counts = Counter(str(s) for s in statuses)
    errors = sum(
        c for s, c in counts.items() if s == "error" or s.startswith("error:") or (s.isdigit() and int(s) >= 400)
    )
    return {
        "requests": total,
        "wall_seconds": round(wall_s, 3),
        "rps": round(total / wall_s, 2) if wall_s > 0 else 0.0,
        "errors": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "status_counts": dict(sorted(counts.items())),
        "latency_ms": {
            "avg": round(sum(ordered) / len(ordered), 2) if ordered else 0.0,
            "p50": percentile(ordered, 50),
            "p95": percentile(ordered, 95),
            "p99": percentile(ordered, 99),
            "max": round(ordered[-1], 2) if ordered else 0.0,
        },
        "error_samples": (error_samples or [])[:5],
    }


def _request_once(
    url: str,
    *,
    timeout: float,
    headers: dict[str, str],
    method: str = "GET",
    body: bytes | None = None,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[int | str, float]:
    req = urllib.request.Request(url, method=method, headers=headers, data=body)
    t0 = time.perf_counter()
    try:
        open_fn = opener.open if opener is not None else urllib.request.urlopen
        with open_fn(req, timeout=timeout) as resp:
            resp.read()
            status: int | str = int(resp.status)
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:
            pass
        status = int(exc.code)
    except Exception as exc:  # 连接拒绝 / 超时
        status = f"error:{type(exc).__name__}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return status, elapsed_ms


def run_load(
    base_url: str,
    path: str = "/health",
    *,
    concurrency: int = 16,
    duration: float = 5.0,
    count: int = 0,
    timeout: float = 5.0,
    token: str = "",
    method: str = "GET",
    body: bytes | None = None,
    content_type: str = "",
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    # 本机压测绕过系统 HTTP_PROXY，避免代理把 127.0.0.1 请求转成 502
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    local_target = host in ("127.0.0.1", "localhost", "::1")
    headers = {"User-Agent": "docqa-load-test"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if content_type:
        headers["Content-Type"] = content_type
    latencies: list[float] = []
    statuses: list[int | str] = []
    error_samples: list[str] = []
    lock = threading.Lock()
    done = 0
    deadline = time.perf_counter() + duration if duration > 0 else float("inf")

    def worker() -> None:
        nonlocal done
        worker_opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({})) if local_target else None
        )
        local_lat: list[float] = []
        local_status: list[int | str] = []
        local_errors: list[str] = []
        while True:
            with lock:
                if (count > 0 and done >= count) or time.perf_counter() >= deadline:
                    break
                done += 1
            status, ms = _request_once(
                url,
                timeout=timeout,
                headers=headers,
                method=method,
                body=body,
                opener=worker_opener,
            )
            local_status.append(status)
            local_lat.append(ms)
            if isinstance(status, str) or (isinstance(status, int) and status >= 400):
                if len(local_errors) < 2:
                    local_errors.append(f"{status} after {ms:.1f}ms")
        with lock:
            latencies.extend(local_lat)
            statuses.extend(local_status)
            error_samples.extend(local_errors)

    def worker_timed() -> None:
        worker()

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker_timed, daemon=True) for _ in range(max(1, concurrency))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = max(1e-6, time.perf_counter() - t0)
    return summarize(latencies, statuses, wall, error_samples)


def main() -> int:
    parser = argparse.ArgumentParser(description="docqa 轻量并发压测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--path", default="/health")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--duration", type=float, default=5.0, help="运行秒数（count=0 时生效）")
    parser.add_argument("--count", type=int, default=0, help="总请求数（>0 时忽略 duration）")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--token", default="", help="可选 Bearer Token")
    parser.add_argument("--out", default="", help="可选：把结果 JSON 写入文件")
    args = parser.parse_args()
    result = run_load(
        args.base_url,
        args.path,
        concurrency=args.concurrency,
        duration=args.duration,
        count=args.count,
        timeout=args.timeout,
        token=args.token,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0 if result["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
