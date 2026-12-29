from fastapi import APIRouter, Request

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
def health_check(request: Request) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=request.app.state.settings.service_name,
    )
