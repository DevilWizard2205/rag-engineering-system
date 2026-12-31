from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_runtime
from app.api.schemas.common import HealthResponse, NotReadyResponse, ReadyResponse
from app.services.runtime import RAGRuntime


router = APIRouter(
    tags=["System"],
)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API health",
    description=(
        "Checks whether the API server "
        "is running and responding."
    ),
)
def health_check(request: Request) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=request.app.state.settings.service_name,
    )


@router.get(
    "/ready",
    response_model=ReadyResponse,
    response_description="The local query pipeline initialized.",
    summary="Check local query readiness",
    description="Reports local readiness without calling the generation provider.",
    responses={
        503: {
            "model": NotReadyResponse,
            "description": "The query pipeline is unavailable.",
        },
    },
)
def readiness_check(
    runtime: Annotated[RAGRuntime, Depends(get_runtime)],
) -> ReadyResponse | JSONResponse:
    if runtime.reason is not None:
        body = NotReadyResponse(status="not_ready", reason=runtime.reason)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(mode="json"),
        )
    return ReadyResponse(status="ready", reason=None)
