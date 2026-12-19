import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def e2e_server(tmp_path: Path):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["DEEPSEEK_API_KEY"] = "e2e-dummy-key"
    env["PYTHONPATH"] = str(ROOT)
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
            "--log-level",
            "warning",
        ],
        cwd=str(tmp_path),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                raise RuntimeError(f"E2E server exited early:\n{log_path.read_text(encoding='utf-8')}")
            try:
                with urllib.request.urlopen(base_url + "/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                time.sleep(0.2)
        else:
            log_file.flush()
            raise RuntimeError(f"E2E server not ready:\n{log_path.read_text(encoding='utf-8')}")
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()


@pytest.fixture(scope="session")
def browser():
    channel = os.environ.get("E2E_BROWSER_CHANNEL", "chrome") or None
    with sync_playwright() as p:
        kwargs = {"headless": True, "args": ["--no-sandbox"]}
        if channel:
            kwargs["channel"] = channel
        browser = p.chromium.launch(**kwargs)
        yield browser
        browser.close()


@pytest.fixture()
def page(browser, e2e_server):
    context = browser.new_context(
        base_url=e2e_server,
        permissions=["clipboard-read", "clipboard-write"],
        accept_downloads=True,
        viewport={"width": 1280, "height": 900},
    )
    reg = context.request.post(
        e2e_server + "/auth/register",
        data={"username": "e2e", "password": "password123"},
    )
    if not reg.ok:
        raise RuntimeError(f"E2E auth register failed: {reg.status} {reg.text()}")
    page = context.new_page()
    page.set_default_timeout(10000)
    yield page
    context.close()
