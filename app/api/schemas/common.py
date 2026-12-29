from typing import Literal

from pydantic import BaseModel, Field

from app.services.runtime import UnavailableReason


class HealthResponse(BaseModel):
    status: Literal["healthy"] = Field(
        description="Current API health status"
    )

    service: str = Field(
        description="Name of the running service",
        examples=["rag-engineering-system"],
    )


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    reason: None = Field(examples=[None])


class NotReadyResponse(BaseModel):
    status: Literal["not_ready"]
    reason: UnavailableReason = Field(examples=["empty_index"])
