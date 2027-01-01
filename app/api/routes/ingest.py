"""Local, single-document ingestion. Never use the submitted name as a path."""

import logging

from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.schemas.ask import ErrorResponse
from app.api.schemas.ingest import IngestResponse
from app.services.ingestion import (
    DocumentTooLarge,
    InvalidDocument,
    UnsupportedDocument,
    prepare_chunks,
)
from app.services.runtime import index_document


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["Documents"])


def _store(request: Request, file: UploadFile) -> IngestResponse:
    state = request.app.state
    limit = state.settings.max_upload_bytes
    if file.size is not None and file.size > limit:
        raise HTTPException(413, detail="file_too_large")
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, detail="file_too_large")

    chunks = prepare_chunks(file.filename or "", data)
    with state.documents_lock:
        # Read the latest runtime here, even when two first uploads race.
        if state.runtime.reason in {"not_started", "initialization_failed"}:
            raise HTTPException(503, detail=state.runtime.reason)
        updated, inserted = index_document(
            state.settings, state.runtime, state.upload_resources, chunks
        )
        state.runtime = updated
    return IngestResponse(
        trace_id=request.state.trace_id,
        status="indexed" if inserted else "duplicate",
        document_id=chunks[0].metadata["document_id"],
        chunk_count=len(chunks),
        ready=updated.pipeline is not None,
    )


def _upload_example(status: str) -> dict:
    example = {
        "trace_id": "26e6f4bf-c2f2-4421-95e6-45baf6bf89c7",
        "status": status,
        "document_id": "doc_" + "a" * 64,
        "chunk_count": 1,
        "ready": True,
    }
    return {"application/json": {"example": example}}


@router.post(
    "/ingest",
    summary="Index one local document",
    description=(
        "Upload one UTF-8 .txt, .md, .html or text-based .pdf file. "
        "Indexing uses local models. Future questions can send passages to NVIDIA."
    ),
    status_code=201,
    response_description="Document indexed.",
    responses={
        200: {
            "model": IngestResponse,
            "description": "Already indexed.",
            "content": _upload_example("duplicate"),
        },
        201: {"content": _upload_example("indexed")},
        413: {"model": ErrorResponse, "description": "File or extracted text too large."},
        415: {"model": ErrorResponse, "description": "Unsupported file extension."},
        422: {"model": ErrorResponse, "description": "Invalid upload or no usable text."},
        500: {"model": ErrorResponse, "description": "Indexing failed."},
        503: {"model": ErrorResponse, "description": "Runtime unavailable."},
    },
)
async def ingest(request: Request, response: Response, file: UploadFile) -> IngestResponse:
    # FastAPI has already parsed this form. Reject repeated files and extra fields.
    form = await request.form()
    if len(form.multi_items()) != 1:
        raise HTTPException(422, detail="invalid_request")
    try:
        result = await run_in_threadpool(_store, request, file)
    except HTTPException:
        raise
    except DocumentTooLarge as exc:
        raise HTTPException(413, detail=str(exc)) from None
    except UnsupportedDocument as exc:
        raise HTTPException(415, detail=str(exc)) from None
    except InvalidDocument as exc:
        raise HTTPException(422, detail=str(exc)) from None
    except Exception as exc:
        logger.error(
            "Indexing failed trace_id=%s type=%s", request.state.trace_id, type(exc).__name__
        )
        raise HTTPException(500, detail="ingestion_failed") from None
    if result.status == "duplicate":
        response.status_code = 200
    return result
