"""Exercise the HTTP boundary with the real pipeline and offline test doubles."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest
from openai import APIError, APITimeoutError

from app.api.main import create_app
from tests.api_client import TEST_KEY, authorized_client
from app.api.schemas.ask import AskRequest, AskResponse
from app.core.config import Settings
from app.generation.evidence_verifier import Verification
from app.generation.pipeline import RAGPipeline
from app.services.runtime import RAGRuntime


QUERY = {"query": "When does the library open?"}
ANSWER = "The library opens at noon. [S2] A literal [7] stays text. [S2]"


def api(runtime):
    return create_app(
        settings=Settings(_env_file=None, api_key=TEST_KEY),
        runtime_factory=lambda _: nullcontext(runtime),
    )


@pytest.fixture
def pipeline():
    retriever, llm, verifier = Mock(), Mock(), Mock()
    retriever.search.return_value = [
        (SimpleNamespace(id="uncited-id", text="Private uncited text"), 4.0),
        (SimpleNamespace(id="library_1", text="Private source text",
                         metadata={"file": "private/path"}), -0.5),
    ]
    llm.generate.return_value = ANSWER
    verifier.evaluate.return_value = Verification(True, True, True)
    return RAGPipeline(retriever, llm, evidence_verifier=verifier)


@pytest.fixture
def client(pipeline):
    with authorized_client(api(RAGRuntime(pipeline=pipeline))) as client:
        yield client


def test_citations_are_one_based_deduplicated_and_public(client, pipeline):
    response = client.post("/v1/ask", json={"query": "  " + QUERY["query"] + "  "})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ANSWER
    assert body["citations"] == [{"number": 2, "chunk_id": "library_1", "score": -0.5}]
    assert body["verification_status"] == "supported"
    assert body["verification_checks"]["citations_correct"] is True
    assert body["abstained"] is False and body["abstention_reason"] is None
    assert body["latency_ms"] >= 0
    assert 0 <= body["confidence"] <= 1
    assert 0 <= body["retrieval_confidence"] <= 1
    pipeline.retriever.search.assert_called_once_with(
        query=QUERY["query"], retrieval_top_k=10, final_top_k=5
    )
    for private in ("Private", "uncited-id", "private/path", "prompt", "raw_answer", "context"):
        assert private not in response.text


def test_traces_are_generated_for_each_request(client):
    seen = set()
    for _ in range(2):
        response = client.post("/v1/ask", json=QUERY, headers={"X-Trace-ID": "untrusted"})
        trace = response.headers["X-Trace-ID"]
        assert UUID(trace).version == 4
        assert response.json()["trace_id"] == trace
        seen.add(trace)
    assert len(seen) == 2


@pytest.mark.parametrize("payload", [
    {}, {"query": None}, {"query": 123}, {"query": " \n\t "}, {"query": "x" * 2001},
    {**QUERY, "verify_evidence": False}, {**QUERY, "nvidia_api_key": "secret"},
])
def test_bad_requests_are_rejected_without_generation(client, pipeline, payload):
    response = client.post("/v1/ask", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_request"}
    assert UUID(response.headers["X-Trace-ID"]).version == 4
    pipeline.retriever.search.assert_not_called()
    pipeline.llm.generate.assert_not_called()


def test_upper_length_boundary(client):
    assert client.post("/v1/ask", json={"query": "x" * 2000}).status_code == 200


def test_invalid_json_is_not_echoed(client):
    response = client.post(
        "/v1/ask", content='{"secret":', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert "secret" not in response.text


@pytest.mark.parametrize("reason", ["empty_index", "missing_api_key", "initialization_failed"])
def test_validation_precedes_readiness(reason):
    with authorized_client(api(RAGRuntime(reason=reason))) as client:
        assert client.post("/v1/ask", json={"query": ""}).status_code == 422
        response = client.post("/v1/ask", json=QUERY)
        assert response.status_code == 503
        assert response.json() == {"detail": reason}
        assert UUID(response.headers["X-Trace-ID"]).version == 4


@pytest.mark.parametrize("draft,reason", [
    ("rejected draft", "missing_citations"),
    ("rejected draft [S9]", "invalid_citations"),
    ("rejected draft [S2]", "unsupported_answer"),
])
def test_abstention_hides_draft_score_and_citations(client, pipeline, draft, reason):
    pipeline.llm.generate.return_value = draft
    pipeline.evidence_verifier.evaluate.return_value = Verification(True, False, False)
    response = client.post("/v1/ask", json=QUERY)
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] and body["abstention_reason"] == reason
    assert body["answer"] is None and body["confidence"] is None
    assert body["citations"] == []
    assert "rejected draft" not in response.text and "library_1" not in response.text


def test_local_verifier_skip_preserves_unknown_checks(client, pipeline):
    pipeline.evidence_verifier.evaluate.return_value = Verification(None, None, False)
    body = client.post("/v1/ask", json=QUERY).json()
    assert body["abstention_reason"] == "invalid_citation_placement"
    assert body["verification_checks"]["relevant"] is None


def test_no_verifier_retains_not_run_status(client, pipeline):
    pipeline.evidence_verifier = None
    body = client.post("/v1/ask", json=QUERY).json()
    assert body["answer"] == ANSWER
    assert body["verification_status"] == "not_run"
    assert body["verification_checks"] is None


def test_repaired_answer_uses_final_sources_only(client, pipeline):
    pipeline.citation_repair = True
    pipeline.llm.generate.side_effect = ["The library opens at noon.", '{"C1":[2]}']
    response = client.post("/v1/ask", json=QUERY)
    assert response.json()["answer"] == "The library opens at noon. [S2]"
    assert response.json()["citations"][0]["number"] == 2
    assert "repair" not in response.text


@pytest.mark.parametrize("stage", ["repair", "verification"])
def test_technical_failure_is_not_abstention(client, pipeline, stage):
    if stage == "repair":
        pipeline.citation_repair = True
        pipeline.llm.generate.side_effect = ["No source.", ValueError("private")]
    else:
        pipeline.evidence_verifier.evaluate.side_effect = ValueError("private")
    response = client.post("/v1/ask", json=QUERY)
    assert response.status_code == 502
    assert response.json() == {"detail": f"{stage}_failed"}


@pytest.mark.parametrize("error,code", [
    (RuntimeError("private"), 500),
    (TimeoutError("private"), 504),
    (APITimeoutError(request=Mock()), 504),
    (APIError("private", request=Mock(), body=None), 502),
])
def test_pipeline_errors_are_sanitized(client, pipeline, caplog, error, code):
    pipeline.llm.generate.side_effect = error
    response = client.post("/v1/ask", json=QUERY)
    assert response.status_code == code
    assert response.headers["X-Trace-ID"] in caplog.text
    assert "private" not in response.text + caplog.text
    assert QUERY["query"] not in caplog.text


@pytest.mark.parametrize("change", [
    {"citations": [0]}, {"citations": [1]}, {"citations": [3]},
    {"confidence": float("nan")}, {"verification_checks": None},
])
def test_inconsistent_pipeline_results_fail_closed(client, pipeline, change):
    result = pipeline.ask(QUERY["query"])
    pipeline.ask = Mock(return_value={**result, **change})
    response = client.post("/v1/ask", json=QUERY)
    assert response.status_code == 500
    assert response.json() == {"detail": "invalid_pipeline_result"}


def test_swagger_example_is_a_valid_response(client):
    spec = client.get("/openapi.json").json()
    route = spec["paths"]["/v1/ask"]["post"]
    assert set(route["responses"]) == {
        "200", "400", "401", "413", "422", "429", "500", "502", "503", "504"
    }
    for response in route["responses"].values():
        assert "X-Trace-ID" in response["headers"]
    failure = route["responses"]["503"]["content"]["application/json"]["example"]
    assert failure == {"detail": "empty_index"}
    example = route["responses"]["200"]["content"]["application/json"]["example"]
    assert AskResponse.model_validate_json(json.dumps(example)).citations[0].number == 1
    query = spec["components"]["schemas"]["AskRequest"]["properties"]["query"]
    assert AskRequest(query=query["examples"][0]).query
    assert client.get("/v1/ask").status_code == 405


def test_metrics_count_answers_and_abstentions_without_answer_text(client, pipeline):
    assert client.post("/v1/ask", json=QUERY).json()["abstained"] is False
    pipeline.llm.generate.return_value = "Unsupported draft"
    assert client.post("/v1/ask", json=QUERY).json()["abstained"] is True
    metrics = client.get("/metrics").text
    assert 'rag_query_decisions_total{decision="answered"} 1.0' in metrics
    assert 'rag_query_decisions_total{decision="abstained"} 1.0' in metrics
    assert ANSWER not in metrics and QUERY["query"] not in metrics
