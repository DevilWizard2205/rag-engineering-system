from contextlib import nullcontext

import pytest

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.services.runtime import RAGRuntime
from app.core.config import Settings


@pytest.fixture
def client():
    settings = Settings(_env_file=None, service_name="rag-engineering-system")
    app = create_app(
        settings=settings,
        runtime_factory=lambda _: nullcontext(RAGRuntime(reason="empty_index")),
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health_status_code(client):
    response = client.get("/health")

    assert response.status_code == 200


def test_health_response_body(client):
    response = client.get("/health")

    assert response.json() == {
        "status": "healthy",
        "service": "rag-engineering-system",
    }


def test_health_content_type(client):
    response = client.get("/health")

    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_health_rejects_post(client):
    response = client.post("/health")

    assert response.status_code == 405


def test_swagger_docs(client):
    response = client.get("/docs")

    assert response.status_code == 200


def test_redoc(client):
    response = client.get("/redoc")

    assert response.status_code == 200


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert "/health" in schema["paths"]
    assert "get" in schema["paths"]["/health"]

    assert "HealthResponse" in (
        schema["components"]["schemas"]
    )
