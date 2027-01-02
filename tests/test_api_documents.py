"""Exercise the document lifecycle in a fresh local Chroma collection per test."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock
from uuid import UUID

import pytest

from app.api.main import create_app
from tests.api_client import TEST_KEY, authorized_client
from app.core.config import Settings
from app.generation import nemotron_llm
from app.ingestion.document import Document
from app.retrieval import embeddings, hybrid
from app.retrieval.index_errors import IndexUnavailable
from app.services import ingestion, runtime


DOCS = "/v1/documents"
QUESTION = {"query": "When does Cedar library open?"}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("RAG_") or name.upper() == "NVIDIA_API_KEY":
            monkeypatch.delenv(name)
    return Settings(
        _env_file=None, api_key=TEST_KEY, chroma_dir=tmp_path / "api", nvidia_api_key="test-only"
    )


@pytest.fixture
def models(monkeypatch):
    fake = Mock()
    fake.embedding.return_value.embed_documents.side_effect = (
        lambda texts: [[1.0, 0.0] for _ in texts]
    )
    fake.embedding.return_value.embed_text.return_value = [1.0, 0.0]
    fake.reranker.return_value.rerank.side_effect = (
        lambda query, chunks, top_k: [(chunk, 3.0) for chunk in chunks[:top_k]]
    )
    monkeypatch.setattr(embeddings, "EmbeddingModel", fake.embedding)
    monkeypatch.setattr(hybrid, "CrossEncoderReranker", fake.reranker)
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", fake.llm)
    return fake


@pytest.fixture
def client(settings, models):
    with authorized_client(create_app(settings)) as session:
        yield session


def upload(client, name="cedar.txt", data=b"Cedar library opens at noon.", expected=201):
    response = client.post("/v1/ingest", files={"file": (name, data)})
    assert response.status_code == expected, response.text
    return response.json()["document_id"]


def traced(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert UUID(body["trace_id"]).version == 4
    assert body["trace_id"] == response.headers["X-Trace-ID"]
    return body


def test_empty_list_and_missing_document_do_not_load_models(client, models):
    page = traced(client.get(DOCS))
    assert page["total"] == 0 and page["documents"] == []
    for method in (client.get, client.delete):
        result = method(DOCS + "/doc_" + "a" * 64)
        assert result.status_code == 404
        assert result.json() == {"detail": "document_not_found"}
        assert UUID(result.headers["X-Trace-ID"]).version == 4
    models.embedding.assert_not_called()
    models.reranker.assert_not_called()
    models.llm.assert_not_called()


def test_list_groups_before_paging_and_retains_first_filename(client, models):
    zulu = upload(client, "ZULU.txt", b"a" * 1200)
    assert upload(client, "another.txt", b"a" * 1200, 200) == zulu
    alpha = upload(client, "alpha.md", b"# Heading\nSecret phrase.")
    first = traced(client.get(DOCS, params={"limit": 1}))
    second = traced(client.get(DOCS, params={"limit": 1, "offset": 1}))
    assert first["total"] == second["total"] == 2
    assert first["documents"] == [{
        "file_name": "alpha.md", "file_type": "markdown",
        "document_id": alpha, "chunk_count": 1,
    }]
    assert second["documents"] == [{
        "file_name": "ZULU.txt", "file_type": "txt",
        "document_id": zulu, "chunk_count": 3,
    }]
    assert first["trace_id"] != second["trace_id"]
    assert traced(client.get(DOCS + "?offset=2"))["documents"] == []
    models.llm.return_value.generate.assert_not_called()


def test_detail_has_numeric_chunk_order_and_omits_internal_data(client, settings):
    doc = upload(client, data=b"private-material " * 400)
    response = client.get(f"{DOCS}/{doc}")
    detail = traced(response)
    assert detail["chunk_count"] > 10
    assert detail["chunks"] == [
        {"chunk_id": f"{doc}_chunk_{i}", "chunk_index": i, "page": None}
        for i in range(detail["chunk_count"])
    ]
    for private in ["private-material", "source", "content_hash", "embeddings", str(settings.chroma_dir)]:
        assert private not in response.text


def test_detail_preserves_pdf_page_numbers(client, monkeypatch):
    pages = [
        Document(id=str(i), text="Page text", metadata={"file_type": "pdf", "page": i})
        for i in (1, 3)
    ]
    monkeypatch.setattr(ingestion.DocumentLoader, "load", lambda self, path: pages)
    doc = upload(client, "report.pdf", b"%PDF-1.7")
    detail = traced(client.get(f"{DOCS}/{doc}"))
    assert [chunk["page"] for chunk in detail["chunks"]] == [1, 3]


@pytest.mark.parametrize("params", [{"offset": -1}, {"limit": 0}, {"limit": 101}, {"limit": "x"}])
def test_invalid_pagination(client, params):
    response = client.get(DOCS, params=params)
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_request"}


@pytest.mark.parametrize("bad_id", ["notes.txt", "doc_123", "doc_" + "A" * 64, "doc_" + "0" * 65])
def test_bad_ids_rejected_for_both_operations(client, bad_id):
    for method in (client.get, client.delete):
        response = method(f"{DOCS}/{bad_id}")
        assert response.status_code == 422
        assert response.json() == {"detail": "invalid_request"}


def test_delete_one_version_preserves_other_and_refreshes_both_indexes(client, models):
    removed = upload(client, "same.txt", b"x" * 1200)
    kept = upload(client, "same.txt", b"Maple museum closes at six.")
    retriever = client.app.state.runtime.pipeline.retriever
    deleted = traced(client.delete(f"{DOCS}/{removed}"))
    assert deleted["status"] == "deleted" and deleted["document_id"] == removed
    assert deleted["deleted_chunks"] == 3 and deleted["ready"] is True
    assert client.get("/ready").status_code == 200
    assert client.get(f"{DOCS}/{removed}").status_code == 404
    assert client.delete(f"{DOCS}/{removed}").status_code == 404
    assert traced(client.get(DOCS))["total"] == 1
    assert client.get(f"{DOCS}/{kept}").status_code == 200

    only = [kept + "_chunk_0"]
    assert [chunk.id for chunk in retriever.chunks] == only
    assert [c.id for c, _ in retriever.bm25.search("x")] == only
    assert retriever.vector_store.search([1.0, 0.0])["ids"][0] == only
    assert [c.id for c, _ in retriever.search("x")] == only
    assert models.embedding.return_value.embed_documents.call_count == 2
    models.llm.return_value.generate.assert_not_called()


def test_empty_and_reactivate_reuses_clients_after_multiple_cycles(settings, models):
    app = create_app(settings)
    with authorized_client(app) as client:
        for _ in range(3):
            doc = upload(client)
            assert client.get("/ready").status_code == 200
            retriever = app.state.runtime.pipeline.retriever
            result = traced(client.delete(f"{DOCS}/{doc}"))
            assert result["ready"] is False
            assert retriever.chunks == [] and retriever.bm25 is None
            assert client.get("/health").status_code == 200
            ready = client.get("/ready")
            assert ready.status_code == 503 and ready.json()["reason"] == "empty_index"
            ask = client.post("/v1/ask", json=QUESTION)
            assert ask.status_code == 503 and ask.json() == {"detail": "empty_index"}
        assert upload(client) == doc
        assert app.state.runtime.pipeline.retriever.search("library")[0][0].id == doc + "_chunk_0"
        models.llm.return_value.generate.assert_not_called()
        models.embedding.assert_called_once()
        models.reranker.assert_called_once()
        models.llm.assert_called_once()
    models.llm.return_value.close.assert_called_once()


def test_delete_survives_restart_even_for_startup_pipeline(settings, models):
    with authorized_client(create_app(settings)) as client:
        first = upload(client)
        second = upload(client, "other.txt", b"Another file.")
    with authorized_client(create_app(settings)) as client:
        assert client.delete(f"{DOCS}/{first}").status_code == 200
    with authorized_client(create_app(settings)) as client:
        records = traced(client.get(DOCS))["documents"]
        assert [doc["document_id"] for doc in records] == [second]
        assert not traced(client.delete(f"{DOCS}/{second}"))["ready"]
    with authorized_client(create_app(settings)) as client:
        assert traced(client.get(DOCS))["documents"] == []
        assert client.get("/ready").json()["reason"] == "empty_index"


def test_keyless_management_preserves_missing_key_reason(settings, models):
    no_key = settings.model_copy(update={"nvidia_api_key": None})
    with authorized_client(create_app(no_key)) as client:
        doc = upload(client)
        assert traced(client.get(DOCS))["total"] == 1
        assert traced(client.get(f"{DOCS}/{doc}"))["file_name"] == "cedar.txt"
        assert traced(client.delete(f"{DOCS}/{doc}"))["ready"] is False
        assert client.get("/ready").json()["reason"] == "missing_api_key"
        assert traced(client.get(DOCS))["documents"] == []
    models.llm.assert_not_called()
    models.reranker.assert_not_called()
    models.embedding.assert_called_once()


def test_simultaneous_deletes_only_one_succeeds(client):
    path = f"{DOCS}/{upload(client)}"
    with ThreadPoolExecutor(max_workers=2) as workers:
        responses = list(workers.map(lambda _: client.delete(path), range(2)))
    assert sorted(r.status_code for r in responses) == [200, 404]
    assert client.get("/ready").json()["reason"] == "empty_index"


def test_queued_question_cannot_retrieve_the_last_deleted_chunk(client, models, monkeypatch):
    doc = upload(client)
    pipeline = client.app.state.runtime.pipeline
    original = pipeline.ask
    entered, resume = Event(), Event()

    def delayed(query):
        entered.set()
        assert resume.wait(10)
        return original(query)

    monkeypatch.setattr(pipeline, "ask", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, "/v1/ask", json=QUESTION)
        try:
            assert entered.wait(10)
            assert client.delete(f"{DOCS}/{doc}").status_code == 200
        finally:
            resume.set()
        result = pending.result(timeout=10)
    assert result.status_code == 503 and result.json() == {"detail": "empty_index"}
    models.llm.return_value.generate.assert_not_called()


def test_failed_bm25_preparation_does_not_touch_persisted_chunks(client, monkeypatch, caplog):
    doc = upload(client)
    upload(client, data=b"Another file.")
    monkeypatch.setattr(hybrid, "BM25Retriever", Mock(side_effect=RuntimeError("private-error")))
    failed = client.delete(f"{DOCS}/{doc}")
    assert failed.status_code == 500 and failed.json() == {"detail": "document_operation_failed"}
    assert "private-error" not in failed.text + caplog.text
    assert client.get("/ready").status_code == 200
    assert client.app.state.runtime.pipeline.retriever.vector_store.collection.count() == 2
    assert len(client.app.state.runtime.pipeline.retriever.bm25.chunks) == 2


@pytest.mark.parametrize("failure", ["silent", "lost_acknowledgement"])
def test_uncertain_storage_delete_disables_stale_queries(client, monkeypatch, failure):
    doc = upload(client)
    retriever = client.app.state.runtime.pipeline.retriever
    collection = retriever.vector_store.collection
    delete = collection.delete

    def uncertain(*, ids):
        if failure == "lost_acknowledgement":
            delete(ids=ids)
            raise RuntimeError("unconfirmed")

    monkeypatch.setattr(collection, "delete", uncertain)
    response = client.delete(f"{DOCS}/{doc}")
    assert response.status_code == 500
    assert client.get("/ready").json()["reason"] == "initialization_failed"
    assert client.post("/v1/ask", json=QUESTION).status_code == 503
    with pytest.raises(IndexUnavailable):
        retriever.search("library")


def test_failed_startup_blocks_document_operations(settings, monkeypatch):
    store = Mock()
    monkeypatch.setattr(runtime, "_open_store", store)
    app = create_app(
        settings,
        runtime_factory=lambda _: nullcontext(runtime.RAGRuntime(reason="initialization_failed")),
    )
    with authorized_client(app) as client:
        path = DOCS + "/doc_" + "0" * 64
        for response in [client.get(DOCS), client.get(path), client.delete(path)]:
            assert response.status_code == 503
            assert response.json() == {"detail": "initialization_failed"}
    store.assert_not_called()


def test_swagger_documents_methods(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths[DOCS]) == {"get"}
    item = paths[DOCS + "/{document_id}"]
    assert set(item) == {"get", "delete"}
    for action in item.values():
        assert set(action["responses"]) == {
            "200", "400", "401", "404", "413", "422", "429", "500", "503"
        }


def test_swagger_distinguishes_repeat_uploads(client):
    responses = client.get("/openapi.json").json()["paths"]["/v1/ingest"]["post"]["responses"]
    for code, expected in [("200", "duplicate"), ("201", "indexed")]:
        example = responses[code]["content"]["application/json"]["example"]
        assert example["status"] == expected
        assert UUID(example["trace_id"]).version == 4


def test_inconsistent_metadata_cannot_delete_another_document(client, monkeypatch):
    doc = upload(client)
    other = upload(client, data=b"Another file.")
    store = client.app.state.runtime.pipeline.retriever.vector_store
    incorrect = store.collection.get(where={"document_id": other}, include=["metadatas"])
    remove = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(store.collection, "get", Mock(return_value=incorrect))
        patch.setattr(store, "delete_chunks", remove)
        response = client.delete(f"{DOCS}/{doc}")
        assert response.status_code == 500
        remove.assert_not_called()
    assert store.collection.count() == 2 and traced(client.get(DOCS))["total"] == 2


def test_deletion_and_new_upload_preserve_the_surviving_document(client):
    old = upload(client)
    with ThreadPoolExecutor(max_workers=2) as workers:
        deletion = workers.submit(client.delete, f"{DOCS}/{old}")
        addition = workers.submit(upload, client, "other.txt", b"Entirely new file.")
        assert deletion.result(timeout=10).status_code == 200
        new = addition.result(timeout=10)
    assert client.get("/ready").status_code == 200
    assert [d["document_id"] for d in traced(client.get(DOCS))["documents"]] == [new]
    retriever = client.app.state.runtime.pipeline.retriever
    assert [c.id for c, _ in retriever.search("file")] == [new + "_chunk_0"]
