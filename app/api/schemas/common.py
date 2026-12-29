from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["healthy"] = Field(
        description="Current API health status"
    )

    service: str = Field(
        description="Name of the running service",
        examples=["rag-engineering-system"],
    )