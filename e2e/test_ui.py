"""Playwright 前端 E2E：覆盖首屏/引用高亮/多轮改写/回放/复制/重命名/删除/上传/停止生成。"""

import json
from pathlib import Path

from playwright.sync_api import expect

from tests.helpers import make_pdf


def _wait_idle(page):
    page.wait_for_function(
        "() => document.querySelectorAll('.msg.assistant').length > 0"
        " && !document.querySelector('.answer-text.streaming')"
        " && !document.getElementById('ask-btn').disabled"
    )


def _ask(page, question: str):
    page.fill("#question", question)
    page.click("#ask-btn")
    _wait_idle(page)


def test_chat_citation_highlight_turn_rewrite_replay_and_copy(page):
    page.goto("/")
    expect(page.locator("#doc-select")).to_contain_text("anubis-demo.pdf")
    expect(page.locator("#doc-status")).to_contain_text("1 个文档 / 1 块")

    _ask(page, "CT-001 的战术名称是什么？")
    expect(page.locator(".msg.assistant .answer-text")).to_contain_text("Navi清A外-41")
    expect(page.locator(".msg.assistant .chip")).to_contain_text("anubis-demo.pdf")
    expect(page.locator(".msg.assistant .chip")).to_contain_text("综合")
    # Markdown 列表/表格渲染
    expect(page.locator(".msg.assistant .answer-text ul li")).to_have_count(2)
    expect(page.locator(".msg.assistant .answer-text table th").first).to_contain_text("项目")
    expect(page.locator(".msg.assistant .answer-text table td").last).to_contain_text("演示")
    expect(page.locator(".msg.user .rewrite-note")).to_be_hidden()
    assert page.locator("#session-select").input_value() != ""

    # 点击引用 chip -> 原文弹层 + 摘录 + <mark> 高亮
    page.locator(".msg.assistant .chip").click()
    expect(page.locator("#modal")).to_be_visible()
    expect(page.locator("#modal-title")).to_contain_text("anubis-demo.pdf")
    expect(page.locator(".excerpt-box")).to_contain_text("Navi清A外-41")
    expect(page.locator(".page-text mark")).to_contain_text("CT-001 手枪局 | Navi清A外-41")
    assert page.evaluate("document.querySelector('#modal').contains(document.activeElement)")
    for _ in range(4):
        page.keyboard.press("Tab")
        assert page.evaluate("document.querySelector('#modal').contains(document.activeElement)")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()
    assert "chip" in (page.evaluate("document.activeElement.className") or "")

    # 引用页内嵌图片：缩略图使用 WebP，多图支持上一张/下一张、缩放与下载
    expect(page.locator(".answer-images img")).to_have_count(2)
    expect(page.locator(".answer-images img").first).to_be_visible()
    assert "variant=thumb" in (page.locator(".answer-images img").first.get_attribute("src") or "")
    expect(page.locator(".answer-images .image-caption")).to_have_count(2)
    expect(page.locator(".answer-images .image-caption").first).to_contain_text("第1页")
    page.locator(".image-card").first.click()
    expect(page.locator("#modal")).to_be_visible()
    expect(page.locator("#modal-title")).to_contain_text("图片 1/2")
    expect(page.locator(".page-image-full")).to_be_visible()
    assert "variant=thumb" not in (page.locator(".page-image-full").get_attribute("src") or "")
    page.get_by_role("button", name="下一张图片").click()
    expect(page.locator("#modal-title")).to_contain_text("图片 2/2")
    page.get_by_role("button", name="上一张图片").click()
    expect(page.locator("#modal-title")).to_contain_text("图片 1/2")
    page.get_by_role("button", name="放大图片").click()
    expect(page.locator(".image-zoom-label")).to_have_text("125%")
    page.get_by_role("button", name="重置缩放").click()
    expect(page.locator(".image-zoom-label")).to_have_text("100%")
    expect(page.locator(".image-download")).to_have_attribute("download", "page-1-image-1.jpg")
    expect(page.locator(".image-download")).to_have_attribute("href", "/documents/anubis/pages/1/images/0")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()

    # 复制回答
    copy_btn = page.locator(".msg.assistant .link-btn").first
    copy_btn.click()
    expect(copy_btn).to_have_text("已复制")
    assert "Navi清A外-41" in page.evaluate("navigator.clipboard.readText()")

    # 多轮追问：展示“检索理解为”
    _ask(page, "它属于哪一方？")
    expect(page.locator(".msg.assistant")).to_have_count(2)
    expect(page.locator(".msg.user")).to_have_count(2)
    expect(page.locator(".msg.user").nth(1).locator(".rewrite-note")).to_be_visible()
    expect(page.locator(".msg.user").nth(1).locator(".rewrite-note")).to_contain_text("CT-001 属于哪一方？")

    # 新对话后选择历史会话，恢复 4 条消息、引用与改写说明
    session_id = page.locator("#session-select").input_value()
    page.click("#new-chat-btn")
    expect(page.locator(".empty-hint")).to_be_visible()
    page.select_option("#session-select", session_id)
    page.wait_for_function("() => document.querySelectorAll('.msg').length === 4")
    expect(page.locator(".msg.assistant .chip")).to_have_count(2)
    expect(page.locator(".msg.user .rewrite-note").nth(1)).to_be_visible()
    expect(page.locator(".msg.assistant .link-btn")).to_have_count(2)
    expect(page.locator(".msg.assistant .image-card")).to_have_count(4)


def test_rename_and_delete_session(page):
    page.goto("/")
    _ask(page, "CT-001 的战术名称是什么？")
    expect(page.locator("#rename-chat-btn")).to_be_enabled()

    page.click("#rename-chat-btn")
    expect(page.locator("#modal")).to_be_visible()
    assert page.evaluate("document.activeElement.classList.contains('dialog-input')")
    page.fill(".dialog-input", "改名后的会话")
    page.keyboard.press("Enter")
    expect(page.locator("#modal")).to_be_hidden()
    expect(page.locator("#chat-status")).to_contain_text("已重命名：改名后的会话")
    expect(page.locator("#session-select option:checked")).to_have_text("改名后的会话")

    page.click("#del-chat-btn")
    expect(page.locator("#modal")).to_be_visible()
    expect(page.locator(".dialog-message")).to_contain_text("删除当前会话及全部消息")
    page.locator("#modal .confirm-primary").click()
    expect(page.locator("#modal")).to_be_hidden()
    expect(page.locator(".empty-hint")).to_be_visible()
    expect(page.locator("#session-select option")).to_have_count(1)
    expect(page.locator("#rename-chat-btn")).to_be_disabled()


def test_upload_progress_and_delete_document(page, tmp_path: Path):
    page.goto("/")
    pdf_path = tmp_path / "mini-e2e.pdf"
    pdf_path.write_bytes(make_pdf("T-081 E2E sample"))

    page.set_input_files("#file-input", str(pdf_path))
    expect(page.locator("#doc-status")).to_contain_text("已上传 mini-e2e.pdf")
    expect(page.locator("#doc-status")).to_contain_text("1 页 / 1 块")
    expect(page.locator("#doc-select option")).to_have_count(3)
    expect(page.locator("#doc-select option:checked")).to_contain_text("mini-e2e.pdf")
    expect(page.locator(".doc-chip")).to_have_count(2)

    uploaded_chip = page.locator(".doc-chip", has_text="mini-e2e.pdf")
    uploaded_chip.locator('button[title="删除文档"]').click()
    expect(page.locator("#modal")).to_be_visible()
    page.locator("#modal .confirm-primary").click()
    expect(page.locator("#modal")).to_be_hidden()
    expect(page.locator("#doc-status")).to_contain_text("已删除 mini-e2e.pdf")
    expect(page.locator(".doc-chip")).to_have_count(1)
    expect(page.locator("#doc-select option")).to_have_count(2)


def test_stop_generation(page):
    page.goto("/")
    page.fill("#question", "慢速生成测试")
    page.click("#ask-btn")
    expect(page.locator("#stop-btn")).to_be_visible()
    page.wait_for_function("() => document.getElementById('status').textContent.includes('生成中')")
    page.click("#stop-btn")

    expect(page.locator(".stopped")).to_contain_text("已停止生成")
    expect(page.locator("#stop-btn")).to_be_hidden()
    expect(page.locator("#ask-btn")).to_be_enabled()
    expect(page.locator(".answer-text.streaming")).to_have_count(0)
    expect(page.locator("#status")).to_have_text("已停止生成")
    expect(page.locator(".retry-btn")).to_contain_text("重新生成")

    # 重新生成：复用上一条用户消息，不重复追加用户气泡
    page.locator(".retry-btn").click()
    expect(page.locator("#stop-btn")).to_be_visible()
    page.wait_for_function("() => document.querySelector('.answer-text.streaming') !== null")
    expect(page.locator(".msg.user")).to_have_count(1)
    page.click("#stop-btn")
    expect(page.locator("#stop-btn")).to_be_hidden()
    expect(page.locator(".stopped")).to_contain_text("已停止生成")
    expect(page.locator(".msg.assistant")).to_have_count(1)
    expect(page.locator(".msg.user")).to_have_count(1)

    # 停止后仍可继续提问
    _ask(page, "CT-001 的战术名称是什么？")
    expect(page.locator(".msg.assistant .answer-text").last).to_contain_text("Navi清A外-41")


def test_multipage_entry_chip_and_images(page):
    page.goto("/")
    _ask(page, "多页测试")
    chip = page.locator(".msg.assistant .chip").first
    expect(chip).to_contain_text("第1-2页")
    expect(page.locator(".answer-images .image-card")).to_have_count(2)
    expect(page.locator(".answer-images .image-caption").first).to_contain_text("第1页")


def test_session_search_export_and_mobile(page):
    page.goto("/")
    _ask(page, "CT-001 的战术名称是什么？")
    page.click("#rename-chat-btn")
    page.fill(".dialog-input", "导出测试会话")
    page.locator("#modal .confirm-primary").click()
    expect(page.locator("#chat-status")).to_contain_text("已重命名：导出测试会话")
    expect(page.locator("#export-json-btn")).to_be_enabled()

    with page.expect_download() as dl_info:
        page.click("#export-json-btn")
    download = dl_info.value
    assert download.suggested_filename.endswith(".json")
    data = json.loads(Path(download.path()).read_text(encoding="utf-8"))
    assert data["session"]["title"] == "导出测试会话"
    assert len(data["messages"]) == 2

    with page.expect_download() as md_info:
        page.click("#export-md-btn")
    md_download = md_info.value
    assert md_download.suggested_filename.endswith(".md")
    md_text = Path(md_download.path()).read_text(encoding="utf-8")
    assert "# 导出测试会话" in md_text and "## 用户" in md_text and "## 助手" in md_text

    page.click("#new-chat-btn")
    page.fill("#session-search", "导出")
    expect(page.locator("#session-select option")).to_have_count(2)
    page.fill("#session-search", "不存在")
    expect(page.locator("#session-select option")).to_have_count(1)

    # 移动端视口：关键控件可见且无横向溢出
    page.set_viewport_size({"width": 390, "height": 844})
    page.fill("#session-search", "")
    expect(page.locator("#question")).to_be_visible()
    expect(page.locator("#ask-btn")).to_be_visible()
    expect(page.locator("#export-md-btn")).to_be_visible()
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 2


def test_register_login_logout_ui(browser, e2e_server):
    from playwright.sync_api import expect

    context = browser.new_context(base_url=e2e_server, viewport={"width": 1280, "height": 900})
    page = context.new_page()
    page.set_default_timeout(10000)
    try:
        page.goto("/")
        expect(page.locator("#auth-screen")).to_be_visible()
        expect(page.locator("#app-main")).to_be_hidden()

        page.click("#auth-toggle")
        expect(page.locator("#auth-submit")).to_have_text("注册并登录")
        page.fill("#auth-username", "newuser")
        page.fill("#auth-password", "password123")
        page.click("#auth-submit")
        expect(page.locator("#app-main")).to_be_visible()
        expect(page.locator("#user-label")).to_contain_text("newuser")
        expect(page.locator("#doc-select")).to_contain_text("anubis-demo.pdf")

        page.click("#logout-btn")
        expect(page.locator("#auth-screen")).to_be_visible()
        page.fill("#auth-username", "newuser")
        page.fill("#auth-password", "wrongpass")
        page.click("#auth-submit")
        expect(page.locator("#auth-error")).to_contain_text("用户名或密码错误")
        page.fill("#auth-password", "password123")
        page.click("#auth-submit")
        expect(page.locator("#app-main")).to_be_visible()
    finally:
        context.close()


def test_session_expiry_redirects_to_login(page):
    page.goto("/")
    expect(page.locator("#app-main")).to_be_visible()
    page.context.clear_cookies()
    page.fill("#question", "CT-001 的战术名称是什么？")
    page.click("#ask-btn")
    expect(page.locator("#auth-screen")).to_be_visible()
    expect(page.locator("#auth-error")).to_contain_text("登录已过期")
    page.fill("#auth-username", "e2e")
    page.fill("#auth-password", "password123")
    page.click("#auth-submit")
    expect(page.locator("#app-main")).to_be_visible()


def test_admin_users_and_change_password_ui(page):
    page.goto("/")
    expect(page.locator("#app-main")).to_be_visible()
    expect(page.locator("#admin-users-btn")).to_be_visible()
    page.click("#admin-users-btn")
    expect(page.locator("#modal-title")).to_contain_text("用户管理")
    expect(page.locator(".admin-row")).to_contain_text("e2e")
    page.fill('.admin-form input[placeholder="用户名"]', "uiuser")
    page.fill('.admin-form input[type="password"]', "password123")
    page.locator('.admin-form button[type="submit"]').click()
    row = page.locator(".admin-row", has_text="uiuser")
    expect(row).to_be_visible()
    row.get_by_role("button", name="重置密码").click()
    expect(page.locator(".admin-note")).to_contain_text("已重置 uiuser 的密码为：")
    row.get_by_role("button", name="禁用").click()
    expect(page.locator(".admin-row", has_text="uiuser")).to_contain_text("已禁用")
    page.locator(".admin-row", has_text="uiuser").get_by_role("button", name="启用").click()
    expect(page.locator(".admin-row", has_text="uiuser")).not_to_contain_text("已禁用")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()

    page.click("#password-btn")
    expect(page.locator("#modal-title")).to_contain_text("修改密码")
    page.fill('input[placeholder="当前密码"]', "password123")
    page.fill('input[placeholder="新密码（至少 8 位）"]', "newpassword123")
    page.locator("#modal .confirm-primary").click()
    page.wait_for_load_state("networkidle")
    expect(page.locator("#app-main")).to_be_visible()
    page.click("#logout-btn")
    expect(page.locator("#auth-screen")).to_be_visible()
    page.fill("#auth-username", "e2e")
    page.fill("#auth-password", "password123")
    page.click("#auth-submit")
    expect(page.locator("#auth-error")).to_contain_text("用户名或密码错误")
    page.fill("#auth-password", "newpassword123")
    page.click("#auth-submit")
    expect(page.locator("#app-main")).to_be_visible()


def test_feedback_chip_preview_and_document_manage(page):
    page.goto("/")
    _ask(page, "CT-001 的战术名称是什么？")

    # 引用 chip 悬停预览
    chip = page.locator(".msg.assistant .chip").first
    chip.hover()
    expect(page.locator("#chip-preview")).to_be_visible()
    expect(page.locator("#chip-preview")).to_contain_text("anubis-demo.pdf")
    page.mouse.move(5, 5)
    expect(page.locator("#chip-preview")).to_be_hidden()

    # 回答反馈 👍
    up = page.get_by_role("button", name="回答有帮助").first
    up.click()
    expect(up).to_have_class("active")
    expect(page.locator(".msg.assistant .answer-feedback")).to_contain_text("已反馈")
    down = page.get_by_role("button", name="回答有问题").first
    down.click()
    expect(down).to_have_class("active")
    expect(up).not_to_have_class("active")

    # 文档管理：重命名 + 标签 + 文件夹
    page.locator('.doc-chip button[title="管理文档"]').first.click()
    expect(page.locator("#modal-title")).to_contain_text("管理文档")
    inputs = page.locator("#modal .admin-form input")
    inputs.nth(0).fill("anubis-renamed.pdf")
    inputs.nth(1).fill("训练")
    inputs.nth(2).fill("pistol, A区")
    page.get_by_role("button", name="保存文档信息").click()
    expect(page.locator("#modal .dialog-message").first).to_contain_text("已保存")
    expect(page.locator("#doc-status")).to_contain_text("已更新文档：anubis-renamed.pdf")
    chip_text = page.locator(".doc-chip").first.inner_text()
    assert "anubis-renamed.pdf" in chip_text and "[训练]" in chip_text and "#pistol" in chip_text
    expect(page.locator("#doc-select")).to_contain_text("anubis-renamed.pdf")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()


def test_session_share_and_pdf_export(page):
    page.goto("/")
    _ask(page, "CT-001 的战术名称是什么？")
    expect(page.locator("#share-chat-btn")).to_be_enabled()
    expect(page.locator("#export-pdf-btn")).to_be_enabled()

    page.click("#share-chat-btn")
    expect(page.locator("#chat-status")).to_contain_text("只读分享链接")
    status = page.locator("#chat-status").inner_text()
    share_url = status.split("链接并复制：", 1)[1].strip()
    assert "/share/" in share_url
    public = page.request.get(share_url)
    assert public.status == 200
    body = public.text()
    assert "CT-001 的战术名称是什么？" in body and "Navi清A外-41" in body

    with page.expect_popup() as popup_info:
        page.click("#export-pdf-btn")
    popup = popup_info.value
    popup.wait_for_load_state()
    assert "/export/html" in popup.url and "print=1" in popup.url
    assert "window.print()" in popup.content()
    popup.close()


def test_account_security_and_audit_ui(page):
    page.goto("/")
    expect(page.locator("#app-main")).to_be_visible()
    page.click("#password-btn")
    expect(page.locator("#modal-title")).to_contain_text("账号设置")
    email_box = page.locator(".section-box", has_text="账号邮箱")
    email_box.locator("input").fill("e2e-admin@example.com")
    email_box.get_by_role("button", name="保存邮箱").click()
    expect(email_box).to_contain_text("邮箱已保存")

    totp_box = page.locator(".section-box", has_text="两步验证")
    totp_box.get_by_role("button", name="开启两步验证").click()
    expect(totp_box.locator(".token-box")).to_contain_text("otpauth://totp/")

    token_box = page.locator(".section-box", has_text="API Token")
    token_box.locator('input[placeholder="Token 名称"]').fill("e2e-reader")
    token_box.get_by_role("button", name="生成 Token").click()
    expect(token_box.locator(".token-box").first).to_contain_text("dq_")
    expect(token_box.locator(".admin-row").first).to_contain_text("e2e-reader")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()

    page.click("#audit-btn")
    expect(page.locator("#modal-title")).to_have_text("审计日志")
    expect(page.locator(".audit-row").first).to_be_visible()
    expect(page.locator('#modal a[href="/admin/audit/export"]')).to_contain_text("导出 CSV")
    expect(page.locator("#modal")).to_contain_text("api_token_created")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()


