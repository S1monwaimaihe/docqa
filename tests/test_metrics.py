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
