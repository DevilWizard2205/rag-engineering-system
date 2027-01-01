"""List, inspect and remove local uploads without calling the generation provider."""

import logging
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request

from app.api.schemas.ask import ErrorResponse
from app.api.schemas.documents import DeleteResponse, DocumentDetail, DocumentList
from app.retrieval.index_errors import IndexUnavailable
from app.services.documents import (
    DOCUMENT_ID,
    DocumentNotFound,
    delete_document,
    find_document,
    read_documents,
)
from app.services.runtime import RAGRuntime, document_store


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/documents", tags=["Documents"])
DocumentPath = Annotated[str, Path(pattern=DOCUMENT_ID, description="ID returned by /v1/ingest.")]
ERRORS = {
    422: {"model": ErrorResponse, "description": "Invalid ID or pagination parameters."},
    500: {"model": ErrorResponse, "description": "Local document operation failed."},
    503: {"model": ErrorResponse, "description": "Local storage unavailable."},
}
ITEM_ERRORS = {
    **ERRORS,
    404: {"model": ErrorResponse, "description": "Unknown or previously deleted document."},
}


@contextmanager
def _locked_store(request: Request):
    state = request.app.state
    with state.documents_lock:
        if state.runtime.reason in {"not_started", "initialization_failed"}:
            raise HTTPException(503, detail=state.runtime.reason)
        try:
            with document_store(state.settings, state.runtime) as store:
                yield store
        except DocumentNotFound:
            raise HTTPException(404, detail="document_not_found") from None
        except Exception as exc:
            if isinstance(exc, IndexUnavailable):
                # The persistent delete could not be confirmed. Refuse stale queries.
                state.runtime = RAGRuntime(reason="initialization_failed")
            logger.error(
                "Document operation failed trace_id=%s type=%s",
                request.state.trace_id, type(exc).__name__,
            )
            raise HTTPException(500, detail="document_operation_failed") from None


@router.get("", summary="List indexed documents", responses=ERRORS)
def list_documents(
    request: Request,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> DocumentList:
    """Sort by filename and document ID. Each upload appears once."""
    with _locked_store(request) as store:
        records = read_documents(store)
        return DocumentList(
            trace_id=request.state.trace_id,
            total=len(records),
            offset=offset,
            limit=limit,
            documents=records[offset:offset + limit],
        )


@router.get("/{document_id}", summary="Inspect document and chunk metadata", responses=ITEM_ERRORS)
def document_detail(request: Request, document_id: DocumentPath) -> DocumentDetail:
    """Match a citation's chunk ID to a file and, for PDFs, its page."""
    with _locked_store(request) as store:
        doc = find_document(store, document_id)
        return DocumentDetail(
            trace_id=request.state.trace_id,
            document_id=doc.document_id,
            file_name=doc.file_name,
            file_type=doc.file_type,
            chunk_count=doc.chunk_count,
            chunks=doc.chunks,
        )


@router.delete("/{document_id}", summary="Delete one indexed document", responses=ITEM_ERRORS)
def remove_document(request: Request, document_id: DocumentPath) -> DeleteResponse:
    """Permanently remove this document's indexed chunks. The original file is untouched."""
    state = request.app.state
    with _locked_store(request) as store:
        doc = find_document(store, document_id)
        state.runtime = delete_document(store, state.runtime, doc)
        return DeleteResponse(
            trace_id=request.state.trace_id,
            status="deleted",
            document_id=document_id,
            deleted_chunks=doc.chunk_count,
            ready=state.runtime.pipeline is not None,
        )
