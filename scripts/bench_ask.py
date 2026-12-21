"""端到端 /ask 并发压测：启动确定性 mock 应用 + 固定 LLM 延迟桩，统计 QPS 与延迟分位。

默认单 worker 内存模式；传入 --workers 2 时使用共享 QDRANT_TEST_URL + 临时 SQLite。
示例：
  uv run python scripts/bench_ask.py --workers 1 --latency-ms 300 --concurrency 16 --count 64 \
      --out data/bench_ask_w1.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.load_test import _request_once, run_load  # noqa: E402

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_json(base_url: str, path: str, payload: dict, token: str = "", timeout: float = 30.0):
    return _request_once(
        base_url + path,
        timeout=timeout,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}" if token else "",
        },
        method="POST",
        body=json.dumps(payload).encode("utf-8"),
        opener=_OPENER,
    )


def _qdrant_delete(collection: str) -> None:
    base = os.environ.get("QDRANT_TEST_URL", "").rstrip("/")
    if not base:
        return
    try:
        req = urllib.request.Request(f"{base}/collections/{collection}", method="DELETE")
        with _OPENER.open(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


def benchmark(
    *,
    workers: int = 1,
    latency_ms: float = 300.0,
    concurrency: int = 16,
    count: int = 64,
    timeout: float = 120.0,
    question: str = "CT-001 的战术名称是什么？",
) -> dict:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    shared = workers > 1
    collection = f"bench_ask_{uuid.uuid4().hex[:8]}" if shared else ""
    tmpdir = Path(tempfile.mkdtemp(prefix="docqa-bench-"))
    log_path = tmpdir / "server.log"
    proc: subprocess.Popen | None = None
    try:
        env = os.environ.copy()
        env.update(
            {
                "DEEPSEEK_API_KEY": "bench-dummy-key",
                "PYTHONPATH": str(ROOT),
                "E2E_ASK_LATENCY_MS": str(latency_ms),
                "UPLOAD_WATCH_INTERVAL": "0",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
        )
        if shared:
            qdrant = env.get("QDRANT_TEST_URL", "").strip()
            if not qdrant:
                raise RuntimeError("--workers > 1 需要设置 QDRANT_TEST_URL")
            env.update(
                {
                    "E2E_SHARED_STORAGE": "1",
                    "E2E_COLLECTION": collection,
                    "DOCQA_REGISTRY": str(tmpdir / "registry.sqlite"),
                    "METRICS_DB": str(tmpdir / "metrics.sqlite"),
                    "AUTH_SECRET": "bench-shared-secret",
                    "E2E_WATCH_INTERVAL": "0",
                }
            )
        log_file = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "tests.e2e.mock_app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                str(workers),
                "--log-level",
                "warning",
            ],
            cwd=str(tmpdir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 60
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                raise RuntimeError(f"bench 服务提前退出:\n{log_path.read_text(encoding='utf-8')}")
            try:
                status, ms = _request_once(
                    base_url + "/ready", timeout=1.0, headers={}, opener=_OPENER
                )
                if status == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ready:
            log_file.flush()
            raise RuntimeError(f"bench 服务未就绪:\n{log_path.read_text(encoding='utf-8')}")
        reg = _post_json(
            base_url,
            "/auth/register",
            {"username": "benchuser", "password": "password123"},
            timeout=30.0,
        )
        if reg[0] != 201:
            raise RuntimeError(f"注册 bench 用户失败: status={reg[0]}")
        # 通过 HTTP 获取 token（_post_json 只返回状态/耗时，这里再用请求读取 body）
        req = urllib.request.Request(
            base_url + "/auth/login",
            data=json.dumps({"username": "benchuser", "password": "password123"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _OPENER.open(req, timeout=30) as resp:
            token = json.loads(resp.read().decode("utf-8"))["token"]
        warm_status, _ = _post_json(
            base_url, "/ask", {"question": question}, token=token, timeout=timeout
        )
        if warm_status != 200:
            raise RuntimeError(f"warmup /ask 失败: status={warm_status}")
        body = json.dumps({"question": question}).encode("utf-8")
        summary = run_load(
            base_url,
            "/ask",
            concurrency=concurrency,
            duration=0,
            count=count,
            timeout=timeout,
            token=token,
            method="POST",
            body=body,
            content_type="application/json",
        )
        return {
            "workers": workers,
            "latency_ms": latency_ms,
            "concurrency": concurrency,
            "question": question,
            "endpoint": "/ask",
            **summary,
        }
    finally:
        if proc is not None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                )
            elif proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if shared:
            _qdrant_delete(collection)
        shutil.rmtree(tmpdir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="docqa /ask 端到端并发压测（固定 LLM 延迟桩）")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--latency-ms", type=float, default=300.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--question", default="CT-001 的战术名称是什么？")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = benchmark(
        workers=args.workers,
        latency_ms=args.latency_ms,
        concurrency=args.concurrency,
        count=args.count,
        timeout=args.timeout,
        question=args.question,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0 if result["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
