"""Playwright 前端 E2E：覆盖首屏/引用高亮/多轮改写/回放/复制/重命名/删除/上传/停止生成。"""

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
    expect(page.locator(".msg.user .rewrite-note")).to_be_hidden()
    assert page.locator("#session-select").input_value() != ""

    # 点击引用 chip -> 原文弹层 + 摘录 + <mark> 高亮
    page.locator(".msg.assistant .chip").click()
    expect(page.locator("#modal")).to_be_visible()
    expect(page.locator("#modal-title")).to_contain_text("anubis-demo.pdf")
    expect(page.locator(".excerpt-box")).to_contain_text("Navi清A外-41")
    expect(page.locator(".page-text mark")).to_contain_text("CT-001 手枪局 | Navi清A外-41")
    page.keyboard.press("Escape")
    expect(page.locator("#modal")).to_be_hidden()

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

    page.once("dialog", lambda dialog: dialog.accept("改名后的会话"))
    page.click("#rename-chat-btn")
    expect(page.locator("#chat-status")).to_contain_text("已重命名：改名后的会话")
    expect(page.locator("#session-select option:checked")).to_have_text("改名后的会话")

    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#del-chat-btn")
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
    page.once("dialog", lambda dialog: dialog.accept())
    uploaded_chip.locator("button").click()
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

    # 停止后仍可继续提问
    _ask(page, "CT-001 的战术名称是什么？")
    expect(page.locator(".msg.assistant .answer-text").last).to_contain_text("Navi清A外-41")
