"""Public metadata only. Never serialize Chroma's metadata dictionaries directly."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, UUID4

from app.services.documents import DOCUMENT_ID


DocumentID = Annotated[str, Field(pattern=DOCUMENT_ID)]


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: DocumentID
    file_name: str
    file_type: str
    chunk_count: int = Field(ge=1)


class DocumentList(BaseModel):
    trace_id: UUID4
    total: int = Field(ge=0, description="Document count before pagination.")
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    documents: list[DocumentSummary]


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    chunk_index: int = Field(ge=0)
    page: int | None = Field(ge=1, description="One-based PDF page, otherwise null.")


class DocumentDetail(DocumentSummary):
    trace_id: UUID4
    chunks: list[ChunkMetadata]


class DeleteResponse(BaseModel):
    trace_id: UUID4
    status: Literal["deleted"]
    document_id: DocumentID
    deleted_chunks: int = Field(ge=1)
    ready: bool
