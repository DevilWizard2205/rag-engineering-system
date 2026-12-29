from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.generation.pipeline import RAGPipeline
from app.services.runtime import RAGRuntime


def get_runtime(request: Request) -> RAGRuntime:
    return request.app.state.runtime


def get_pipeline(runtime: Annotated[RAGRuntime, Depends(get_runtime)]) -> RAGPipeline:
    if runtime.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=runtime.reason,
        )
    return runtime.pipeline
