"""Offline lifespan tests. All external clients and model loaders are replaced."""

import os
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from fastapi import Depends
from pydantic import ValidationError

from app.api.dependencies import get_pipeline
from app.api.main import create_app
from tests.api_client import TEST_KEY, authorized_client
from app.api.schemas.common import NotReadyResponse, ReadyResponse
from app.core.config import Settings
from app.generation import nemotron_llm
from app.services import runtime


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("RAG_") or name.upper() == "NVIDIA_API_KEY":
            monkeypatch.delenv(name)
    return Settings(
        _env_file=None,
        api_key=TEST_KEY,
        nvidia_api_key="test-only-key",
        chroma_dir=tmp_path / "api",
        retrieval_top_k=12,
        final_top_k=3,
        nemotron_model="test-model",
        max_tokens=512,
        citation_repair=True,
    )


@pytest.fixture
def backend(monkeypatch):
    fake = Mock()
    fake.store.return_value.collection.count.return_value = 2
    monkeypatch.setattr(runtime, "_open_store", fake.store)
    monkeypatch.setattr(runtime, "_load_retriever", fake.retriever)
    monkeypatch.setattr(nemotron_llm, "OpenAI", fake.client)
    monkeypatch.setattr(nemotron_llm, "load_dotenv", fake.dotenv)
    return fake


def add_probe(app):
    # Test the dependency without exposing an extra endpoint in the service.
    @app.get("/_test_pipeline")
    def probe(pipeline=Depends(get_pipeline)):
        return {"same_instance": pipeline is app.state.runtime.pipeline}


def test_startup_reuses_pipeline_and_releases_clients(settings, backend):
    app = create_app(settings)
    add_probe(app)
    backend.store.assert_not_called()
    assert app.state.runtime.reason == "not_started"
    with authorized_client(app) as client:
        for _ in range(3):
            ready = client.get("/ready")
            assert ready.status_code == 200
            assert ready.json() == {"status": "ready", "reason": None}
            assert client.get("/_test_pipeline").json() == {"same_instance": True}

        pipeline = app.state.runtime.pipeline
        assert pipeline.retrieval_top_k == 12
        assert pipeline.final_top_k == 3
        assert pipeline.citation_repair
        assert pipeline.evidence_verifier.llm is pipeline.llm
        assert pipeline.llm.model_name == "test-model"
        assert pipeline.llm.max_tokens == 512
        backend.store.assert_called_once_with(settings)
        backend.retriever.assert_called_once_with(settings, backend.store.return_value)
        backend.client.assert_called_once()
        assert backend.client.call_args.kwargs["api_key"] == "test-only-key"
        backend.dotenv.assert_not_called()
        backend.client.return_value.chat.completions.create.assert_not_called()
        backend.client.return_value.close.assert_not_called()
        backend.store.return_value.close.assert_not_called()

    backend.client.return_value.close.assert_called_once_with()
    backend.store.return_value.close.assert_called_once_with()
    assert app.state.runtime.reason == "not_started"
    assert app.state.runtime.pipeline is None


def test_no_key_keeps_health_available(settings, backend):
    app = create_app(Settings(_env_file=None, api_key=TEST_KEY))
    add_probe(app)
    with authorized_client(app) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready", "reason": "missing_api_key"}
        assert client.get("/_test_pipeline").status_code == 503
    backend.store.assert_not_called()
    backend.client.assert_not_called()


def test_readiness_schema_examples_match_status_codes(settings):
    spec = create_app(settings).openapi()
    responses = spec["paths"]["/ready"]["get"]["responses"]
    for code, expected_status, example in [
        ("200", "ready", None),
        ("503", "not_ready", "empty_index"),
    ]:
        schema = responses[code]["content"]["application/json"]["schema"]
        name = schema["$ref"].split("/")[-1]
        fields = spec["components"]["schemas"][name]["properties"]
        assert fields["status"]["const"] == expected_status
        assert fields["reason"]["examples"] == [example]


def test_ready_response_rejects_failure_reason():
    with pytest.raises(ValidationError):
        ReadyResponse(status="ready", reason="not_started")


def test_not_ready_response_requires_failure_reason():
    with pytest.raises(ValidationError):
        NotReadyResponse(status="not_ready", reason=None)


def test_empty_index_skips_models_and_bm25(settings, backend):
    backend.store.return_value.collection.count.return_value = 0
    with authorized_client(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready", "reason": "empty_index"}
        backend.store.return_value.close.assert_called_once_with()
    backend.retriever.assert_not_called()
    backend.client.assert_not_called()
    backend.store.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("failed_stage", ["store", "retriever", "client", "pipeline"])
def test_failed_startup_is_safe_and_releases_resources(
    failed_stage, settings, backend, monkeypatch, caplog
):
    monkeypatch.setattr(runtime, "RAGPipeline", backend.pipeline)
    getattr(backend, failed_stage).side_effect = RuntimeError("sensitive-detail")
    with authorized_client(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        for _ in range(2):
            response = client.get("/ready")
            assert response.status_code == 503
            assert response.json() == {
                "status": "not_ready",
                "reason": "initialization_failed",
            }
        assert "sensitive-detail" not in caplog.text
        assert "test-only-key" not in caplog.text
        getattr(backend, failed_stage).assert_called_once()
        if failed_stage != "store":
            backend.store.return_value.close.assert_called_once_with()
        if failed_stage == "pipeline":
            backend.client.return_value.close.assert_called_once_with()


def test_injected_runtime_is_scoped_to_each_lifespan(settings, backend):
    events = []

    @contextmanager
    def factory(config):
        assert config is settings
        events.append("start")
        try:
            yield runtime.RAGRuntime(pipeline=Mock())
        finally:
            events.append("stop")

    app = create_app(settings, runtime_factory=factory)
    for _ in range(2):
        with authorized_client(app) as client:
            assert client.get("/ready").status_code == 200
    assert events == ["start", "stop", "start", "stop"]
    backend.store.assert_not_called()


def test_verification_can_be_disabled(settings, backend):
    config = Settings(
        _env_file=None, nvidia_api_key="test-only-key", verify_evidence=False
    )
    with runtime.open_runtime(config) as state:
        assert state.pipeline.evidence_verifier is None
        assert state.pipeline.citation_repair is False


def test_cli_still_loads_environment_key(monkeypatch, backend):
    monkeypatch.setenv("NVIDIA_API_KEY", "cli-only")
    llm = nemotron_llm.NemotronLLM()
    backend.dotenv.assert_called_once()
    assert backend.client.call_args.kwargs["api_key"] == "cli-only"
    llm.close()
    backend.client.return_value.close.assert_called_once_with()
