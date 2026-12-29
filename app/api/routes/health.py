from fastapi import APIRouter

from app.api.schemas.common import HealthResponse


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
def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service="rag-engineering-system",
    )