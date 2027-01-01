from typing import Literal

from pydantic import BaseModel, Field, UUID4

from app.api.schemas.documents import DocumentID


class IngestResponse(BaseModel):
    trace_id: UUID4
    status: Literal["indexed", "duplicate"]
    document_id: DocumentID
    chunk_count: int = Field(ge=1, description="Total chunks for this document.")
    ready: bool = Field(description="Whether the local query pipeline is available.")
