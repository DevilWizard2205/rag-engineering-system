from typing import Literal

from pydantic import BaseModel, Field, UUID4


class IngestResponse(BaseModel):
    trace_id: UUID4
    status: Literal["indexed", "duplicate"]
    document_id: str = Field(pattern=r"^doc_[a-f0-9]{64}$")
    chunk_count: int = Field(ge=1, description="Total chunks for this document.")
    ready: bool = Field(description="Whether the local query pipeline is available.")
