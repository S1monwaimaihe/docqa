"""用 Playwright 对本地运行中的 Demo/应用抓取作品集截图。

示例：
  uv run python scripts/capture_demo.py --base-url http://127.0.0.1:8001 \
      --username demo --password Starport2026 --out docs/screenshots
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def capture(base_url: str, username: str, password: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    channel = os.environ.get("E2E_BROWSER_CHANNEL", "chrome") or None
    with sync_playwright() as p:
        kwargs = {"headless": True, "args": ["--no-sandbox"]}
        if channel:
            kwargs["channel"] = channel
        browser = p.chromium.launch(**kwargs)
        context = browser.new_context(
            base_url=base_url,
            viewport={"width": 1440, "height": 1000},
            device_scale_factor=1,
            accept_downloads=True,
        )
        page = context.new_page()
        page.set_default_timeout(20000)

        def shot(name: str, full_page: bool = False) -> None:
            path = out_dir / name
            page.screenshot(path=str(path), full_page=full_page)
            saved.append(path)
            print(path)

        # 1) 登录页
        page.goto("/")
        expect(page.locator("#auth-screen")).to_be_visible()
        page.wait_for_timeout(400)
        shot("01-login.png")

        # 登录
        page.fill("#auth-username", username)
        page.fill("#auth-password", password)
        page.click("#auth-submit")
        expect(page.locator("#app-main")).to_be_visible()
        expect(page.locator(".doc-chip").first).to_be_visible()
        page.wait_for_timeout(500)

        # 2) 提问 + 回答 + 引用 + 相关图片
        page.fill("#question", "NOVA 手册里 CT-001 的战术名称和区域是什么？")
        page.click("#ask-btn")
        page.wait_for_function(
            "() => document.querySelectorAll('.msg.assistant').length > 0"
            " && !document.querySelector('.answer-text.streaming')"
            " && !document.getElementById('ask-btn').disabled",
            timeout=120000,
        )
        expect(page.locator(".msg.assistant .answer-text")).to_contain_text("北极星")
        expect(page.locator(".msg.assistant .chip").first).to_be_visible()
        try:
            expect(page.locator(".answer-images img").first).to_be_visible(timeout=15000)
        except Exception:
            pass
        page.wait_for_timeout(800)
        shot("02-chat-citation-image.png", full_page=True)

        # 3) 引用原文高亮弹层
        page.locator(".msg.assistant .chip").first.click()
        expect(page.locator("#modal")).to_be_visible()
        expect(page.locator(".page-text")).to_contain_text("北极星")
        page.wait_for_timeout(400)
        shot("03-citation-highlight.png")
        page.keyboard.press("Escape")
        expect(page.locator("#modal")).to_be_hidden()

        # 4) 文档管理（重命名/标签/文件夹/替换/共享）
        manage = page.locator('.doc-chip button[title="管理文档"]').first
        manage.click()
        expect(page.locator("#modal-title")).to_contain_text("管理文档")
        expect(page.locator("#modal")).to_contain_text("替换版本")
        page.wait_for_timeout(400)
        shot("04-doc-manage.png")
        page.keyboard.press("Escape")
        expect(page.locator("#modal")).to_be_hidden()

        # 5) 账号安全（邮箱 / TOTP / API Token）
        page.click("#password-btn")
        expect(page.locator("#modal-title")).to_contain_text("账号设置")
        expect(page.locator("#modal")).to_contain_text("两步验证")
        expect(page.locator("#modal")).to_contain_text("API Token")
        page.wait_for_timeout(400)
        shot("05-account-security.png")
        page.keyboard.press("Escape")

        context.close()
        browser.close()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取 docqa 作品集截图")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--username", default=os.environ.get("DEMO_USERNAME", "demo"))
    parser.add_argument("--password", default=os.environ.get("DEMO_PASSWORD", "Starport2026"))
    parser.add_argument("--out", default="docs/screenshots")
    args = parser.parse_args()
    capture(args.base_url, args.username, args.password, Path(args.out))


if __name__ == "__main__":
    main()
