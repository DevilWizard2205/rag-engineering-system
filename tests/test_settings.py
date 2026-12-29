"""Offline API settings tests. No database or inference clients are created."""

import os
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.main import create_app
from app.services.runtime import RAGRuntime
from app.core.config import PROJECT_ROOT, SEED_INDEX, Settings


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("RAG_") or name.upper() == "NVIDIA_API_KEY":
            monkeypatch.delenv(name)


def test_defaults_work_without_credentials():
    settings = Settings(_env_file=None)
    assert settings.service_name == "rag-engineering-system"
    assert settings.nvidia_api_key is None
    assert (settings.retrieval_top_k, settings.final_top_k) == (10, 5)
    assert settings.verify_evidence is True
    assert settings.citation_repair is False
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.chroma_dir == PROJECT_ROOT / "data" / "api_chroma"
    assert settings.chroma_collection == "rag_api_chunks"


def test_example_env_matches_defaults():
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert settings == Settings(_env_file=None)


def test_dotenv_and_environment_override(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "NVIDIA_API_KEY=example-key\nOPENAI_API_KEY=unused\n"
        "RAG_RETRIEVAL_TOP_K=18\nRAG_FINAL_TOP_K=6\n"
        "RAG_CITATION_REPAIR=true\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setenv("RAG_FINAL_TOP_K", "7")
    settings = Settings(_env_file=dotenv)
    assert settings.retrieval_top_k == 18
    assert settings.final_top_k == 7
    assert settings.citation_repair is True
    assert settings.nvidia_api_key.get_secret_value() == "example-key"
    assert "OPENAI_API_KEY" not in settings.model_dump()


def test_typo_in_rag_dotenv_setting_fails(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("RAG_FNAL_TOP_K=7\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="fnal_top_k"):
        Settings(_env_file=dotenv)


def test_whitespace_key_is_missing(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "  ")
    assert Settings(_env_file=None).nvidia_api_key is None


def test_secret_is_excluded_from_output_and_error_messages(monkeypatch):
    key = "test-key-do-not-log"
    monkeypatch.setenv("NVIDIA_API_KEY", key)
    settings = Settings(_env_file=None)
    assert settings.nvidia_api_key.get_secret_value() == key
    assert key not in repr(settings)
    assert key not in settings.model_dump_json()
    assert "nvidia_api_key" not in settings.model_dump()
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, final_top_k=11)
    assert key not in str(exc.value)


@pytest.mark.parametrize(
    "values",
    [
        {"retrieval_top_k": 0},
        {"final_top_k": -1},
        {"retrieval_top_k": 5, "final_top_k": 6},
        {"rrf_k": 0},
        {"max_upload_bytes": 0},
        {"max_tokens": 0},
        {"temperature": -0.1},
        {"confidence_threshold": 1.01},
        {"confidence_threshold": -0.01},
        {"embedding_model": "   "},
        {"verify_evidence": False, "citation_repair": True},
    ],
)
def test_invalid_pipeline_config_is_rejected(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


@pytest.mark.parametrize(
    "directory",
    ["data/chroma", SEED_INDEX, "data/api_chroma/../chroma", SEED_INDEX / "nested"],
)
def test_seed_index_is_reserved(directory):
    with pytest.raises(ValidationError, match="seed index"):
        Settings(_env_file=None, chroma_dir=directory)


def test_paths_are_project_relative_and_do_not_create_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative = Settings(_env_file=None, chroma_dir="data/custom")
    assert relative.chroma_dir == PROJECT_ROOT / "data" / "custom"
    absolute = Settings(_env_file=None, chroma_dir=tmp_path / "index")
    assert absolute.chroma_dir == tmp_path / "index"
    assert not absolute.chroma_dir.exists()


def test_health_uses_the_app_settings_without_exposing_secrets(monkeypatch):
    monkeypatch.setenv("RAG_SERVICE_NAME", "test-api")
    monkeypatch.setenv("NVIDIA_API_KEY", "private-test-value")
    settings = Settings(_env_file=None)
    app = create_app(
        settings=settings,
        runtime_factory=lambda _: nullcontext(RAGRuntime(reason="empty_index")),
    )
    monkeypatch.setenv("RAG_SERVICE_NAME", "changed-after-startup")
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.json() == {"status": "healthy", "service": "test-api"}
        assert "private-test-value" not in client.get("/openapi.json").text
