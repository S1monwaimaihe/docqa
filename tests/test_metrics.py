from metrics import Metrics, normalize_path


def test_normalize_path_replaces_dynamic_segments():
    assert normalize_path("/sessions/abc123/messages") == "/sessions/{session_id}/messages"
    assert normalize_path("/sessions/abc123") == "/sessions/{session_id}"
    assert normalize_path("/documents/d1/pages/7") == "/documents/{doc_id}/pages/{page}"
    assert normalize_path("/documents/d1") == "/documents/{doc_id}"
    assert normalize_path("/ask") == "/ask"


def test_metrics_render_contains_counters_and_gauges():
    m = Metrics()
    m.record("POST", "/ask", 200, 0.5)
    m.record("POST", "/ask", 200, 0.25)
    m.record("GET", "/sessions/abc/messages", 404, 0.01)
    text = m.render(chunks=201, documents=2, sessions=3)
    assert 'docqa_requests_total{method="POST",path="/ask",status="200"} 2' in text
    assert 'docqa_requests_total{method="GET",path="/sessions/{session_id}/messages",status="404"} 1' in text
    assert 'docqa_request_duration_seconds_sum{path="/ask"} 0.750000' in text
    assert 'docqa_request_duration_seconds_count{path="/ask"} 2' in text
    assert "docqa_chunks 201" in text
    assert "docqa_documents 2" in text
    assert "docqa_sessions 3" in text


def test_metrics_histogram_slow_llm_cost_and_image_failures():
    from metrics import Metrics

    m = Metrics()
    m.record("POST", "/ask", 200, 0.2)
    m.record("POST", "/sessions/abc/messages", 200, 3.0)
    m.record_llm(1_000_000, 500_000, ok=True)
    m.record_llm(0, 0, ok=False)
    m.record_image_failure("extract")
    body = m.render(
        chunks=5,
        entries=2,
        documents=1,
        sessions=1,
        input_price_per_1m=1.0,
        output_price_per_1m=2.0,
    )
    assert "docqa_entries 2" in body
    assert 'docqa_slow_requests_total{path="/ask"} 1' not in body
    assert 'docqa_slow_requests_total{path="/sessions/{session_id}/messages"} 1' in body
    assert 'docqa_request_duration_seconds_bucket{path="/ask",le="0.25"} 1' in body
    assert 'docqa_request_duration_seconds_bucket{path="/ask",le="0.1"} 0' in body
    assert "docqa_request_duration_seconds_bucket{path=\"/ask\",le=\"+Inf\"} 1" in body
    assert 'docqa_llm_requests_total{status="ok"} 1' in body
    assert 'docqa_llm_requests_total{status="error"} 1' in body
    assert "docqa_llm_prompt_tokens_total 1000000" in body
    assert "docqa_llm_completion_tokens_total 500000" in body
    assert "docqa_llm_estimated_cost_usd_total 2.000000" in body
    assert 'docqa_image_failures_total{kind="extract"} 1' in body


def test_shared_metrics_aggregates_multiple_workers(tmp_path):
    from metrics import Metrics

    db = str(tmp_path / "metrics.sqlite")
    a = Metrics()
    b = Metrics()
    a.attach_shared(db)
    b.attach_shared(db)
    try:
        a.record("POST", "/ask", 200, 0.2)
        b.record("POST", "/ask", 200, 3.0)
        a.record_llm(1000, 500, ok=True)
        b.record_llm(2000, 1000, ok=True)
        b.record_image_failure("extract")
        b.record_watcher()
        text = a.render(
            chunks=1,
            entries=0,
            documents=1,
            sessions=1,
            input_price_per_1m=1.0,
            output_price_per_1m=1.0,
        )
        assert 'docqa_requests_total{method="POST",path="/ask",status="200"} 2' in text
        assert 'docqa_slow_requests_total{path="/ask"} 1' in text
        assert 'docqa_llm_prompt_tokens_total 3000' in text
        assert 'docqa_llm_completion_tokens_total 1500' in text
        assert 'docqa_image_failures_total{kind="extract"} 1' in text
        assert "docqa_watcher_ingested_total 1" in text
        usage = a.daily_llm_usage()
        assert usage["prompt_tokens"] == 3000 and usage["completion_tokens"] == 1500
        assert usage["calls"] == 2
        assert b.daily_llm_usage()["prompt_tokens"] == 3000
    finally:
        a.close_shared()
        b.close_shared()
