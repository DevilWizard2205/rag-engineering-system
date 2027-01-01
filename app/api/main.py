from contextlib import ExitStack, asynccontextmanager
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.concurrency import contextmanager_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.ask import router as ask_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.ingest import router as ingest_router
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
        async with (
            contextmanager_in_threadpool(manager) as runtime,
            contextmanager_in_threadpool(ExitStack()) as upload_resources,
        ):
            app.state.upload_resources = upload_resources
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

    app.state.documents_lock = Lock()
    app.state.settings = settings if settings is not None else Settings()
    app.state.runtime = inactive

    @app.middleware("http")
    async def trace_request(request: Request, call_next):
        request.state.trace_id = uuid4()
        response = await call_next(request)
        response.headers["X-Trace-ID"] = str(request.state.trace_id)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation report may echo input and extra fields.
        return JSONResponse(status_code=422, content={"detail": "invalid_request"})

    app.include_router(health_router)
    app.include_router(ask_router)
    app.include_router(ingest_router)
    app.include_router(documents_router)

    return app


app = create_app()
