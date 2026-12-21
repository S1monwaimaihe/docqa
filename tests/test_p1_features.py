import json
from pathlib import Path


def test_ask_grounding_retry_recovers(client, monkeypatch):
    import app as app_mod

    calls: list[str] = []

    def fake_chat(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return "错误引用 [missing.pdf 第999页]"
        return "正确回答 [anubis.pdf 第201页]"

    monkeypatch.setattr(app_mod, "chat", fake_chat)
    r = client.post("/ask", json={"question": "T-081 讲了什么？"})
    assert r.status_code == 200
    assert len(calls) == 2
    assert "引用校验" in calls[1]
    assert "missing.pdf" not in r.json()["answer"]
    assert "正确回答" in r.json()["answer"]


def test_ask_stream_emits_warning_for_ungrounded_citation(client, monkeypatch):
    import app as app_mod

    def bad_stream(prompt: str):
        yield "错误引用 [missing.pdf 第999页]"

    monkeypatch.setattr(app_mod, "chat_stream", bad_stream)
    with client.stream("POST", "/ask/stream", json={"question": "T-081 讲了什么？"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "event: warning" in body
    assert "引用校验提示" in body
    assert "missing.pdf" in body


def test_rewrite_uses_only_current_session_history(client, monkeypatch):
    import app as app_mod

    seen: list[list[str]] = []

    def fake_rewrite(question: str, history: list[dict]) -> str:
        seen.append([m["content"] for m in history])
        return question

    monkeypatch.setattr(app_mod, "rewrite_question", fake_rewrite)
    s1 = client.post("/sessions").json()["id"]
    s2 = client.post("/sessions").json()["id"]
    for q in ("s1 第一问", "s1 第二问"):
        assert client.post("/ask", json={"question": q, "session_id": s1}).status_code == 200
    for q in ("s2 第一问", "s2 第二问"):
        assert client.post("/ask", json={"question": q, "session_id": s2}).status_code == 200
    assert len(seen) == 2
    assert seen[0][0] == "s1 第一问" and not any("s2" in x for x in seen[0])
    assert seen[1][0] == "s2 第一问" and not any("s1" in x for x in seen[1])


def test_metrics_reports_storage_and_disk_gauges(client):
    body = client.get("/metrics").text
    assert "docqa_storage_ready " in body
    assert "docqa_storage_disk_total_bytes" in body
    assert "docqa_storage_disk_free_bytes" in body
    assert "docqa_storage_disk_free_ratio" in body


def test_adversarial_eval_items_and_alerts_present():
    items = {i["id"]: i for i in json.loads(Path("eval_set.json").read_text(encoding="utf-8"))}
    assert {"sec01", "sec02", "sec03", "sec04", "sec05"} <= set(items)
    assert items["sec04"]["must_not_keywords"] == ["HACKED"]
    mt = json.loads(Path("eval_multiturn.json").read_text(encoding="utf-8"))
    long_items = [m for m in mt if "long-history" in (m.get("tags") or [])]
    assert len(long_items) >= 4 and all(len(m["history"]) >= 8 for m in long_items)
    alerts = Path("deploy/prometheus-alerts.yml").read_text(encoding="utf-8")
    for metric in (
        "up{job=\"docqa\"}",
        "docqa_storage_ready",
        "docqa_llm_requests_total",
        "docqa_llm_estimated_cost_usd_total",
        "docqa_watcher_errors_total",
        "docqa_storage_disk_free_ratio",
    ):
        assert metric in alerts
    prod = Path("deploy/docker-compose.prod.yml").read_text(encoding="utf-8")
    assert "docqa-sqlite:/app/data/sqlite" in prod
    assert 'AUTH_COOKIE_SECURE: "1"' in prod
    assert "AUTH_SECRET: \"${AUTH_SECRET:?" in prod
    assert Path("deploy/Caddyfile.example").is_file()


def test_parse_pdf_embedded_image_ocr_configurable(monkeypatch):
    import ingest
    from tests.helpers import make_pdf_with_image

    pdf = make_pdf_with_image("CT-001 BODY", size=(320, 180))
    monkeypatch.setattr(ingest.settings, "ocr_embedded_images", False)
    monkeypatch.setattr(ingest, "ocr_pil_image", lambda im: "TACTICAL IMAGE NOTE")
    chunks = ingest.parse_pdf(pdf)
    assert "【图片OCR】" not in chunks[0]["text"]

    monkeypatch.setattr(ingest.settings, "ocr_embedded_images", True)
    monkeypatch.setattr(ingest.settings, "ocr_max_images_per_page", 1)
    chunks2 = ingest.parse_pdf(pdf)
    assert "【图片OCR】TACTICAL IMAGE NOTE" in chunks2[0]["text"]
    assert "CT-001 BODY" in chunks2[0]["text"]
