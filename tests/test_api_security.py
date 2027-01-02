"""Check the ASGI boundary with test credentials, no models and no provider traffic."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.guard import FORM_OVERHEAD, RequestGuard, SlidingWindow
from app.api.main import create_app
from app.api.telemetry import Telemetry, access
from app.core.config import Settings
from app.services.runtime import RAGRuntime
from tests.api_client import TEST_KEY, authorized_client


AUTH = {"X-API-Key": TEST_KEY}
DOC_ID = "doc_" + "b" * 64
PROTECTED = [
    ("POST", "/v1/ask"), ("POST", "/v1/ingest"), ("GET", "/v1/documents"),
    ("GET", "/v1/documents/" + DOC_ID), ("DELETE", "/v1/documents/" + DOC_ID),
    ("GET", "/metrics"),
]


def make_app(**overrides):
    config = Settings(_env_file=None, api_key=TEST_KEY, **overrides)
    return create_app(config, runtime_factory=lambda _: nullcontext(RAGRuntime(reason="empty_index")))


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unconfigured_server_fails_closed(value):
    factory = Mock(side_effect=AssertionError("Must not even initialize the provider"))
    settings = Settings(_env_file=None, api_key=value, nvidia_api_key="provider-secret")
    with TestClient(create_app(settings, runtime_factory=factory)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/ready").json()["reason"] == "api_key_not_configured"
        for method, path in PROTECTED:
            r = client.request(method, path, headers=AUTH)
            assert r.status_code == 503
            assert r.json() == {"detail": "api_key_not_configured"}
            assert UUID(r.headers["X-Trace-ID"]).version == 4
    factory.assert_not_called()


@pytest.mark.parametrize("values", [
    {"api_key": "too-short"}, {"api_key": "x" * 129}, {"api_key": TEST_KEY + " é"},
    {"api_key": TEST_KEY, "nvidia_api_key": TEST_KEY},
    {"rate_limit_per_minute": 0}, {"max_request_bytes": 0},
])
def test_rejects_bad_settings_without_exposing_credentials(values):
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, **values)
    assert TEST_KEY not in str(error.value)


def test_secret_is_excluded_from_config_and_schema(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", TEST_KEY)
    config = Settings(_env_file=None)
    assert config.api_key.get_secret_value() == TEST_KEY
    schema = create_app(config).openapi()
    assert TEST_KEY not in repr(config) + config.model_dump_json() + json.dumps(schema)
    scheme = schema["components"]["securitySchemes"]["ServiceKey"]
    assert (scheme["in"], scheme["name"], scheme["type"]) == ("header", "X-API-Key", "apiKey")
    for path, methods in schema["paths"].items():
        for op in methods.values():
            if path in ("/health", "/ready"):
                assert "security" not in op
            else:
                assert op["security"] == [{"ServiceKey": []}]
                assert {"401", "413", "429", "503"} <= op["responses"].keys()
                assert "Retry-After" in op["responses"]["429"]["headers"]


@pytest.mark.parametrize("method,path", PROTECTED)
def test_every_private_operation_requires_one_header(method, path):
    with TestClient(make_app()) as client:
        for headers in [
            {}, {"X-API-Key": "bad"}, {"Authorization": "Bearer " + TEST_KEY},
            [("X-API-Key", TEST_KEY), ("x-api-key", TEST_KEY)],
        ]:
            response = client.request(method, path, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "unauthorized"}
            assert response.headers["WWW-Authenticate"] == "APIKey"
            assert response.headers["Cache-Control"] == "no-store"
            assert UUID(response.headers["X-Trace-ID"]).version == 4
        assert client.request(method, path + "?api_key=" + TEST_KEY).status_code == 401


def test_sliding_window_is_atomic_and_expires_individual_entries():
    clock = Mock(return_value=0.0)
    limit = SlidingWindow(4, clock)
    assert limit.admit() == 0
    clock.return_value = 0.25
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: limit.admit(), range(40)))
    assert responses.count(0) == 3
    assert responses.count(60) == 37
    clock.return_value = 59.999
    assert limit.admit() == 1
    clock.return_value = 60
    assert limit.admit() == 0
    assert limit.admit() == 1
    clock.return_value = 60.25
    assert limit.admit() == 0


def test_budget_is_per_app_and_independent_of_ip_and_metrics():
    with TestClient(make_app(rate_limit_per_minute=1)) as client:
        assert client.post("/v1/ask").status_code == 401
        assert client.post("/v1/ask", headers=AUTH).status_code == 422
        response = client.delete("/v1/documents/" + DOC_ID, headers={
            **AUTH, "X-Forwarded-For": "192.0.2.1",
        })
        assert response.status_code == 429
        assert response.json() == {"detail": "rate_limited"}
        assert 1 <= int(response.headers["Retry-After"]) <= 60
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["reason"] == "empty_index"
        metrics = client.get("/metrics", headers=AUTH)
        assert metrics.status_code == 200 and 'status="429"' in metrics.text
        assert client.get("/metrics", headers=AUTH).status_code == 429
    with authorized_client(make_app(rate_limit_per_minute=1)) as other:
        assert other.post("/v1/ask").status_code == 422


def send_chunks(*, chunks, path="/v1/ask", headers=(), authorized=True, **config):
    # Exercise raw ASGI frames. HTTP clients may silently fix a mismatched length.
    async def exchange():
        delivered = []

        async def endpoint(scope, receive, send):
            while True:
                frame = await receive()
                delivered.append(frame["body"])
                if not frame["more_body"]:
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        auth = [(b"x-api-key", TEST_KEY.encode())] if authorized else []
        scope = {"type": "http", "path": path, "method": "POST", "headers": [*auth, *headers]}
        recv = AsyncMock(side_effect=[
            {"type": "http.request", "body": part, "more_body": i + 1 < len(chunks)}
            for i, part in enumerate(chunks)
        ])
        send = AsyncMock()
        settings = Settings(_env_file=None, api_key=TEST_KEY, **config)
        await RequestGuard(endpoint, settings, Telemetry())(scope, recv, send)
        response = send.await_args_list[0].args[0]
        assert dict(response["headers"])[b"x-trace-id"]
        return response["status"], recv.await_count, b"".join(delivered)

    return asyncio.run(exchange())


def test_guard_rejects_before_reading_body():
    large = [(b"content-length", b"999999999")]
    assert send_chunks(chunks=[], headers=large, authorized=False) == (401, 0, b"")
    assert send_chunks(chunks=[], headers=large) == (413, 0, b"")
    assert send_chunks(chunks=[], headers=[(b"x-api-key", b"\xff")], authorized=False) == (401, 0, b"")


@pytest.mark.parametrize("headers", [
    [(b"content-length", b"-2")],
    [(b"content-length", b"2"), (b"content-length", b"2")],
    [(b"content-length", b"2"), (b"transfer-encoding", b"chunked")],
])
def test_malformed_lengths_are_rejected_before_read(headers):
    assert send_chunks(chunks=[], headers=headers) == (400, 0, b"")


def test_actual_bytes_checked_before_handler_for_unknown_or_wrong_length():
    assert send_chunks(chunks=[b"ab", b"cd"], max_request_bytes=4) == (200, 2, b"abcd")
    for headers in ([], [(b"content-length", b"4")], [(b"transfer-encoding", b"chunked")]):
        assert send_chunks(
            chunks=[b"ab", b"cde", b"unread"], headers=headers, max_request_bytes=4
        ) == (413, 2, b"")
    for length in (b"1", b"3"):
        assert send_chunks(chunks=[b"ab"], headers=[(b"content-length", length)]) == (400, 1, b"")


def test_multipart_overhead_is_bounded_and_large_bodies_replay():
    assert send_chunks(
        path="/v1/ingest", max_upload_bytes=1, chunks=[b"x" * FORM_OVERHEAD, b"yz"]
    ) == (413, 2, b"")
    body = b"a" * (1024 * 1024 + 2)
    assert send_chunks(path="/v1/ingest", chunks=[body, b"b"]) == (200, 2, body + b"b")


def test_access_events_and_metrics_only_expose_route_templates():
    app = make_app()
    with patch.object(access, "info") as sink, authorized_client(app) as client:
        r = client.post("/v1/ask?secret=secret-query", json={"query": "private-question"},
                        headers={"X-Trace-ID": "caller-controlled"})
        assert r.status_code == 503
        client.get("/v1/documents/private-identifier")
        client.get("/unknown-private-path")
        events = [json.loads(c.args[0]) for c in sink.call_args_list]
        assert events[0]["trace_id"] == r.headers["X-Trace-ID"]
        assert events[0]["duration_ms"] >= 0
        assert events[1]["route"] == "/v1/documents/{document_id}"
        assert events[2]["route"] == "unmatched"
        output = client.get("/metrics")
        assert output.headers["content-type"].startswith("text/plain")
        assert "rag_http_request_duration_seconds_bucket" in output.text
        snapshot = output.text + json.dumps(events)
        for text in (TEST_KEY, "private-", "secret-query", "caller-controlled"):
            assert text not in snapshot
        assert r.headers["X-Trace-ID"] not in output.text


def test_unexpected_error_has_safe_body_and_same_trace():
    app = make_app()

    @app.get("/test-error")
    def crash():
        raise RuntimeError("sensitive detail")

    with patch.object(access, "info") as sink, authorized_client(app) as client:
        response = client.get("/test-error")
        assert response.status_code == 500 and response.json() == {"detail": "internal_error"}
        raw = sink.call_args.args[0]
        assert "sensitive detail" not in raw
        assert json.loads(raw)["trace_id"] == response.headers["X-Trace-ID"]
