"""多 worker + watcher + 备份恢复集成 E2E（需要 QDRANT_TEST_URL 指向可用的 Qdrant）。"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.helpers import make_pdf

ROOT = Path(__file__).resolve().parents[1]
QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not QDRANT_TEST_URL,
    reason="设置 QDRANT_TEST_URL 后运行多 worker 集成 E2E（CI 已配置）",
)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http(
    base_url: str,
    method: str,
    path: str,
    *,
    token: str = "",
    payload: dict | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return int(resp.status), json.loads(body)
            except ValueError:
                return int(resp.status), body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(body)
        except ValueError:
            return int(exc.code), body


def _qdrant_delete_collection(collection: str) -> None:
    req = urllib.request.Request(
        f"{QDRANT_TEST_URL.rstrip('/')}/collections/{collection}", method="DELETE"
    )
    try:
        with _OPENER.open(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


def _qdrant_points(collection: str) -> int:
    req = urllib.request.Request(f"{QDRANT_TEST_URL.rstrip('/')}/collections/{collection}")
    with _OPENER.open(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    result = data.get("result", {})
    return int(result.get("points_count") or 0)


def test_multiworker_watcher_backup_restore_e2e(tmp_path):
    collection = f"e2e_mw_{uuid.uuid4().hex[:8]}"
    restore_collection = f"{collection}_restore"
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(
        {
            "DEEPSEEK_API_KEY": "e2e-dummy-key",
            "PYTHONPATH": str(ROOT),
            "E2E_SHARED_STORAGE": "1",
            "QDRANT_TEST_URL": QDRANT_TEST_URL,
            "E2E_COLLECTION": collection,
            "DOCQA_REGISTRY": str(tmp_path / "registry.sqlite"),
            "METRICS_DB": str(tmp_path / "metrics.sqlite"),
            "AUTH_SECRET": "e2e-shared-secret-for-multiworker",
            "UPLOAD_WATCH_INTERVAL": "0.2",
            "E2E_WATCH_INTERVAL": "0.2",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    log_path = tmp_path / "server.log"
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
            "2",
            "--log-level",
            "warning",
        ],
        cwd=str(tmp_path),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 60
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                raise RuntimeError(f"E2E 服务提前退出:\n{log_path.read_text(encoding='utf-8')}")
            if (tmp_path / "registry.sqlite").exists():
                try:
                    status, _ = _http(base_url, "GET", "/ready", timeout=1)
                    if status == 200:
                        ready = True
                        break
                except Exception:
                    pass
            time.sleep(0.2)
        assert ready, log_path.read_text(encoding="utf-8")

        # 1) 注册与令牌跨 worker 有效（共享 AUTH_SECRET + 共享 SQLite）
        status, body = _http(
            base_url, "POST", "/auth/register", payload={"username": "mworker", "password": "password123"}
        )
        assert status == 201, body
        assert isinstance(body, dict)
        token = body["token"]

        def call_me(_: int) -> int:
            s, _b = _http(base_url, "GET", "/auth/me", token=token)
            return s

        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(call_me, range(20)))
        assert statuses == [200] * 20

        # 2) 会话写入与列表跨 worker 可见（共享 ConversationStore SQLite）
        status, sess = _http(base_url, "POST", "/sessions", token=token)
        assert status == 201 and isinstance(sess, dict)
        sid = sess["id"]

        def list_sessions(_: int) -> tuple[int, list[str]]:
            s, b = _http(base_url, "GET", "/sessions", token=token)
            ids = [x["id"] for x in b.get("sessions", [])] if isinstance(b, dict) else []
            return s, ids

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(list_sessions, range(20)))
        assert all(s == 200 and sid in ids for s, ids in results)

        # 3) 共享限流跨 worker：同 IP 注册 20 次/分钟，后续应出现 429
        register_statuses: list[int] = []
        for _ in range(25):
            s, _b = _http(base_url, "POST", "/auth/register", payload={"username": "x", "password": "short"})
            register_statuses.append(s)
        assert 429 in register_statuses and 400 in register_statuses

        # 4) watcher 跨 worker 自动入库 + 共享 Qdrant 检索
        uploads = tmp_path / "data" / "uploads"
        (uploads / "mw-autopass.pdf").write_bytes(make_pdf("T-077 multiworker autopass"))
        deadline = time.time() + 30
        seen = False
        while time.time() < deadline:
            s, docs_body = _http(base_url, "GET", "/documents", token=token)
            names = (
                [d["filename"] for d in docs_body.get("documents", [])]
                if s == 200 and isinstance(docs_body, dict)
                else []
            )
            if "mw-autopass.pdf" in names:
                seen = True
                break
            time.sleep(0.2)
        assert seen, log_path.read_text(encoding="utf-8")

        s, ask_body = _http(
            base_url,
            "POST",
            "/ask",
            token=token,
            payload={"question": "T-077 的战术名称是什么？"},
        )
        assert s == 200 and isinstance(ask_body, dict) and ask_body.get("answer"), ask_body
        assert ask_body.get("sources"), ask_body

        # 5) 备份与恢复到新集合/新目录，验证 SQLite、uploads 与 Qdrant 点均可恢复
        bk = tmp_path / "backup"
        backup_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "backup.py"),
            "--data-dir",
            str(tmp_path / "data"),
            "--sqlite-dir",
            str(tmp_path),
            "--qdrant-url",
            QDRANT_TEST_URL,
            "--collection",
            collection,
            "--out",
            str(bk),
            "--keep",
            "0",
        ]
        backup_proc = subprocess.run(
            backup_cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=180
        )
        assert backup_proc.returncode == 0, backup_proc.stderr + backup_proc.stdout
        manifest = json.loads((bk / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["qdrant_snapshot"]["collection"] == collection
        assert any(x["name"] == "registry.sqlite" for x in manifest["sqlite_files"])
        assert any(x["name"] == "mw-autopass.pdf" for x in manifest["uploads"])

        restored_data = tmp_path / "restored_data"
        restored_sqlite = tmp_path / "restored_sqlite"
        restore_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "restore.py"),
            str(bk),
            "--data-dir",
            str(restored_data),
            "--sqlite-dir",
            str(restored_sqlite),
            "--qdrant-url",
            QDRANT_TEST_URL,
            "--collection",
            restore_collection,
            "--recreate-qdrant",
        ]
        restore_proc = subprocess.run(
            restore_cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=180
        )
        assert restore_proc.returncode == 0, restore_proc.stderr + restore_proc.stdout
        assert (restored_data / "uploads" / "mw-autopass.pdf").is_file()
        conn = sqlite3.connect(restored_sqlite / "registry.sqlite")
        try:
            users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            doc_names = {r[0] for r in conn.execute("SELECT filename FROM documents").fetchall()}
        finally:
            conn.close()
        assert users_count >= 1 and "mw-autopass.pdf" in doc_names
        assert _qdrant_points(restore_collection) > 0
    finally:
        if os.name == "nt":
            # Windows 下 uvicorn --workers 2 会 spawn 子进程，必须按进程树结束避免残留
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        elif proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_file.close()
        _qdrant_delete_collection(collection)
        _qdrant_delete_collection(restore_collection)
