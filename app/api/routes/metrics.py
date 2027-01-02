"""Expose only app-specific counters and duration histograms."""

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest


router = APIRouter(tags=["System"])


@router.get("/metrics", response_class=Response, summary="Read Prometheus metrics",
            responses={200: {"content": {"text/plain": {}}}})
def metrics(request: Request) -> Response:
    return Response(
        generate_latest(request.app.state.telemetry.registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
