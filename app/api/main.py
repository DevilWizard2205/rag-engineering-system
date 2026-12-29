from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import contextmanager_in_threadpool

from app.api.routes.health import router as health_router
from app.core.config import Settings
from app.services.runtime import RAGRuntime, RuntimeFactory, open_runtime


def create_app(
    settings: Settings | None = None,
    *,
    runtime_factory: RuntimeFactory = open_runtime,
) -> FastAPI:
    inactive = RAGRuntime(reason="not_started")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = runtime_factory(app.state.settings)
        async with contextmanager_in_threadpool(manager) as runtime:
            app.state.runtime = runtime
            try:
                yield
            finally:
                app.state.runtime = inactive

    app = FastAPI(
        lifespan=lifespan,
        title="RAG Engineering System",
        description=(
            "Retrieval-Augmented Generation API with "
            "hybrid retrieval, cross-encoder reranking, "
            "grounded generation and citation verification."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = settings if settings is not None else Settings()
    app.state.runtime = inactive
    app.include_router(health_router)

    return app


app = create_app()
