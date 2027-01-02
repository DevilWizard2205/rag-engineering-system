"""Offline API tests with temporary Chroma storage and no model downloads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
from uuid import UUID
from unittest.mock import Mock

import pytest

from app.api.main import create_app
from tests.api_client import TEST_KEY, authorized_client
from app.core.config import Settings
from app.generation import nemotron_llm
from app.ingestion.document import Document
from app.retrieval import embeddings, hybrid
from app.services import ingestion, runtime


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("RAG_") or name.upper() == "NVIDIA_API_KEY":
            monkeypatch.delenv(name)
    return Settings(
        _env_file=None, api_key=TEST_KEY, chroma_dir=tmp_path / "api", nvidia_api_key="test-only",
        max_upload_bytes=1024,
    )


@pytest.fixture
def models(monkeypatch):
    fake = Mock()
    fake.embedding.return_value.embed_documents.side_effect = (
        lambda texts: [[1.0, 0.0] for _ in texts]
    )
    fake.embedding.return_value.embed_text.return_value = [1.0, 0.0]
    fake.reranker.return_value.rerank.side_effect = (
        lambda query, chunks, top_k: [(chunk, 4.0) for chunk in chunks[:top_k]]
    )
    monkeypatch.setattr(embeddings, "EmbeddingModel", fake.embedding)
    monkeypatch.setattr(hybrid, "CrossEncoderReranker", fake.reranker)
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", fake.llm)
    return fake


def upload(client, name="hours.txt", content=b"Cedar library opens at noon."):
    return client.post("/v1/ingest", files={"file": (name, content)})


def test_first_upload_immediately_supports_queries_and_persists(settings, models):
    app = create_app(settings)
    with authorized_client(app) as client:
        assert client.get("/ready").json()["reason"] == "empty_index"
        response = upload(client)
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["status"] == "indexed" and body["chunk_count"] == 1
        assert body["ready"] and client.get("/ready").status_code == 200
        assert UUID(body["trace_id"]).version == 4
        assert response.headers["X-Trace-ID"] == body["trace_id"]
        assert "noon" not in response.text
        models.llm.return_value.generate.assert_not_called()
        models.llm.return_value.generate.side_effect = [
            "Cedar library opens at noon. [S1]",
            '{"relevant":true,"faithful":true,"groups":{"C1":{"supported":true,'
            '"quotes":{"[S1]":"Cedar library opens at noon."}}}}',
        ]
        answer = client.post("/v1/ask", json={"query": "When does Cedar library open?"})
        assert answer.status_code == 200, answer.text
        assert answer.json()["verification_status"] == "supported"
        assert answer.json()["citations"][0]["chunk_id"] == body["document_id"] + "_chunk_0"

    models.llm.return_value.close.assert_called_once()
    assert app.state.runtime.reason == "not_started"
    with authorized_client(app) as client:
        assert client.get("/ready").status_code == 200
        repeated = upload(client, "renamed.TXT")
        assert repeated.status_code == 200 and repeated.json()["status"] == "duplicate"
        assert repeated.json()["document_id"] == body["document_id"]
        models.embedding.return_value.embed_documents.assert_called_once()
        assert app.state.runtime.pipeline.retriever.vector_store.collection.count() == 1


def test_new_content_updates_both_indexes_without_reloading_models(settings, models):
    with authorized_client(create_app(settings)) as client:
        one = upload(client).json()
        two = upload(client, content=b"Maple museum closes at six.").json()
        assert one["document_id"] != two["document_id"]
        retriever = client.app.state.runtime.pipeline.retriever
        assert len(retriever.chunks) == len(retriever.bm25.chunks) == 2
        assert retriever.vector_store.collection.count() == 2
        found = retriever.search("Maple")
        assert {row.id for row, _ in found} == {
            doc["document_id"] + "_chunk_0" for doc in (one, two)
        }
        models.embedding.assert_called_once()
        models.reranker.assert_called_once()
        models.llm.assert_called_once()
        models.llm.return_value.generate.assert_not_called()


def test_concurrent_duplicates_write_once(settings, models):
    with authorized_client(create_app(settings)) as client:
        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(lambda _: upload(client), range(2)))
        assert sorted(r.status_code for r in results) == [200, 201]
        assert len({r.json()["document_id"] for r in results}) == 1
        models.embedding.return_value.embed_documents.assert_called_once()
        assert len(client.app.state.runtime.pipeline.retriever.chunks) == 1


def test_local_indexing_without_key_can_be_opened_later(settings, models):
    no_key = settings.model_copy(update={"nvidia_api_key": None})
    with authorized_client(create_app(no_key)) as client:
        first = upload(client, "test.md", b"# Local document")
        assert first.status_code == 201 and not first.json()["ready"]
        assert client.get("/ready").json()["reason"] == "missing_api_key"
        models.reranker.assert_not_called()
        models.llm.assert_not_called()
    with authorized_client(create_app(settings)) as client:
        assert client.get("/ready").status_code == 200
        assert len(client.app.state.runtime.pipeline.retriever.chunks) == 1


def test_failed_first_write_can_retry_and_failed_append_does_not_change_bm25(
    settings, models, caplog
):
    with authorized_client(create_app(settings)) as client:
        embed = models.embedding.return_value.embed_documents
        embed.side_effect = RuntimeError("private-data")
        failed = upload(client)
        assert failed.status_code == 500
        assert failed.json() == {"detail": "ingestion_failed"}
        assert "private-data" not in caplog.text
        assert client.get("/ready").json()["reason"] == "empty_index"
        models.llm.return_value.close.assert_called_once()
        embed.side_effect = None
        embed.return_value = [[1.0, 0.0]]
        assert upload(client).status_code == 201
        embed.side_effect = RuntimeError("private-data")
        assert upload(client, content=b"Other.").status_code == 500
        retriever = client.app.state.runtime.pipeline.retriever
        assert len(retriever.bm25.chunks) == retriever.vector_store.collection.count() == 1
        assert client.get("/ready").status_code == 200


@pytest.fixture
def empty_client(settings, monkeypatch):
    writer = Mock(side_effect=AssertionError("Unexpected index write"))
    monkeypatch.setattr("app.api.routes.ingest.index_document", writer)
    with authorized_client(create_app(
        settings, runtime_factory=lambda _: nullcontext(runtime.RAGRuntime(reason="empty_index"))
    )) as client:
        yield client
    writer.assert_not_called()


@pytest.mark.parametrize("name, content, status, reason", [
    ("../escape.txt", b"hello", 422, "invalid_filename"),
    ("bad.exe", b"hello", 415, "unsupported_file_type"),
    ("empty.txt", b"", 422, "empty_document"),
    ("blank.md", b"   \n", 422, "empty_document"),
    ("image.html", b"<script>ignore me</script>", 422, "empty_document"),
    ("symbols.txt", b"!?!!!", 422, "empty_document"),
    ("binary.txt", b"abc\x00def", 422, "invalid_document"),
    ("broken.txt", b"\xff\xfe", 422, "invalid_document"),
    ("fake.pdf", b"definitely not a PDF", 422, "invalid_document"),
    ("broken.pdf", b"%PDF-1.4\n%%EOF", 422, "invalid_document"),
    ("large.txt", b"a" * 1025, 413, "file_too_large"),
])
def test_rejects_bad_files_before_embedding(empty_client, name, content, status, reason):
    response = upload(empty_client, name, content)
    assert response.status_code == status, response.text
    assert response.json() == {"detail": reason}
    assert UUID(response.headers["X-Trace-ID"]).version == 4


def test_accepts_file_at_limit_and_splits_long_words(settings, models):
    with authorized_client(create_app(settings)) as client:
        result = upload(client, content=b"a" * 1024)
        assert result.status_code == 201
        assert result.json()["chunk_count"] == 3
        assert len(client.app.state.runtime.pipeline.retriever.chunks) == 3


def test_requires_exactly_one_file(empty_client):
    part = ("file", ("note.txt", b"test"))
    for files in [None, [part, part], [part, ("verify_evidence", (None, "false"))]]:
        response = empty_client.post("/v1/ingest", files=files)
        assert response.status_code == 422
        assert response.json() == {"detail": "invalid_request"}


def test_html_output_excludes_client_and_temporary_paths():
    chunks = ingestion.prepare_chunks("about.HTML", b"<script>hidden()</script><p>Hello</p>")
    assert chunks[0].text == "Hello"
    assert chunks[0].metadata["file_name"] == "about.HTML"
    assert "source" not in chunks[0].metadata
    assert all(value is not None for value in chunks[0].metadata.values())


def test_pdf_keeps_page_numbers_and_unique_ids(monkeypatch):
    pages = [
        Document(id=str(i), text="Repeated sentence.", metadata={"page": i, "file_type": "pdf"})
        for i in (1, 2)
    ]
    monkeypatch.setattr(ingestion.DocumentLoader, "load", lambda self, path: pages)
    chunks = ingestion.prepare_chunks("report.pdf", b"%PDF-1.4")
    assert [chunk.metadata["page"] for chunk in chunks] == [1, 2]
    assert len({chunk.id for chunk in chunks}) == 2
    assert len({chunk.metadata["document_id"] for chunk in chunks}) == 1


def test_extracted_text_limit(empty_client, monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_CHUNKS", 1)
    response = upload(empty_client, content=b"A" * 501)
    assert response.status_code == 413
    assert response.json() == {"detail": "too_much_text"}


def test_swagger_documents_upload(empty_client):
    spec = empty_client.get("/openapi.json").json()
    op = spec["paths"]["/v1/ingest"]["post"]
    assert "multipart/form-data" in op["requestBody"]["content"]
    assert set(op["responses"]) == {
        "200", "201", "400", "401", "413", "415", "422", "429", "500", "503"
    }
