"""Run a query on the shared pipeline and publish only its final decision."""

import logging
from time import perf_counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.dependencies import get_pipeline, get_runtime
from app.api.schemas.ask import AskRequest, AskResponse, Citation, ErrorResponse
from app.retrieval.index_errors import IndexUnavailable
from app.services.runtime import RAGRuntime


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["Questions"])

ANSWER_EXAMPLE = {
    "trace_id": "deb6930d-3501-4338-8863-8e363e81224a",
    "latency_ms": 1250.4,
    "abstained": False,
    "answer": "Hybrid retrieval combines semantic search with lexical matching. [S1]",
    "citations": [{"number": 1, "chunk_id": "retrieval_chunk_2", "score": 2.1972}],
    "retrieval_confidence": 0.9,
    "confidence": 0.71,
    "verification_status": "supported",
    "verification_checks": {
        "relevant": True, "faithful": True, "citations_correct": True,
    },
}


def _citations(result: dict) -> list[Citation]:
    rows = result["results"]
    citations = []
    for number in result["citations"]:
        # Check before indexing. Zero would otherwise select the final chunk.
        if type(number) is not int or not 1 <= number <= len(rows):
            raise ValueError("Invalid citation number")
        chunk, score = rows[number - 1]
        citations.append(Citation(number=number, chunk_id=chunk.id, score=score))
    return citations


def public_result(result: dict, trace_id: UUID, latency_ms: float) -> AskResponse:
    if result["verification_status"] == "error":
        if result.get("abstention_reason") == "repair_error":
            raise HTTPException(502, detail="repair_failed")
        raise HTTPException(502, detail="verification_failed")

    # An abstained result may still contain rejected citations and a draft score.
    abstained = result["abstained"]
    return AskResponse(
        trace_id=trace_id,
        latency_ms=latency_ms,
        abstained=abstained,
        abstention_reason=result["abstention_reason"],
        answer=None if abstained else result["answer"],
        citations=[] if abstained else _citations(result),
        confidence=None if abstained else result["confidence"],
        retrieval_confidence=result["retrieval_confidence"],
        verification_status=result["verification_status"],
        verification_checks=result["verification_checks"],
    )


def _pipeline_error(exc: Exception) -> HTTPException:
    # Keep the provider SDK out of the API import path and the empty-index case.
    from openai import APIError, APITimeoutError

    if isinstance(exc, (TimeoutError, APITimeoutError)):
        return HTTPException(504, detail="pipeline_timeout")
    if isinstance(exc, APIError):
        return HTTPException(502, detail="provider_error")
    return HTTPException(500, detail="pipeline_error")


_TRACE_HEADER = {
    "X-Trace-ID": {
        "description": "Server-generated request identifier.",
        "schema": {"type": "string", "format": "uuid"},
    }
}


def _error_doc(description: str, code: str) -> dict:
    return {
        "model": ErrorResponse,
        "description": description,
        "headers": _TRACE_HEADER,
        "content": {"application/json": {"example": {"detail": code}}},
    }


@router.post(
    "/ask",
    summary="Ask a question about indexed documents",
    description=(
        "An answer or an evidence-based abstention returns 200. "
        "A valid request can send your question and matching passages to NVIDIA."
    ),
    response_model=AskResponse,
    responses={
        200: {
            "headers": _TRACE_HEADER,
            "content": {"application/json": {"example": ANSWER_EXAMPLE}},
        },
        422: _error_doc("Invalid question or unexpected fields.", "invalid_request"),
        500: _error_doc("Internal pipeline or output error.", "pipeline_error"),
        502: _error_doc("Generation or verification failed.", "verification_failed"),
        503: _error_doc("The query pipeline is unavailable.", "empty_index"),
        504: _error_doc("The pipeline timed out.", "pipeline_timeout"),
    },
)
def ask(
    body: AskRequest,
    request: Request,
    runtime: Annotated[RAGRuntime, Depends(get_runtime)],
) -> AskResponse:
    # Check readiness after validating the request so bad input always returns 422.
    pipeline = get_pipeline(runtime)
    trace_id = request.state.trace_id
    start = perf_counter()
    try:
        result = pipeline.ask(body.query)
    except IndexUnavailable as exc:
        # A queued query can acquire the retrieval lock after the last delete.
        raise HTTPException(503, detail=exc.reason) from None
    except Exception as exc:
        logger.error("Query failed trace_id=%s type=%s", trace_id, type(exc).__name__)
        raise _pipeline_error(exc) from None

    duration_ms = round((perf_counter() - start) * 1000, 2)
    try:
        output = public_result(result, trace_id, duration_ms)
        request.state.decision = "abstained" if output.abstained else "answered"
        return output
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        logger.error("Invalid query result trace_id=%s", trace_id)
        raise HTTPException(500, detail="invalid_pipeline_result") from None
