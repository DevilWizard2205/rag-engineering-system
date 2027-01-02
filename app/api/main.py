from contextlib import ExitStack, asynccontextmanager, nullcontext
from threading import Lock

from fastapi import FastAPI, Request, Security
from fastapi.concurrency import contextmanager_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.guard import ERRORS, RequestGuard, api_key
from app.api.routes.ask import router as ask_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.ingest import router as ingest_router
from app.api.routes.metrics import router as metrics_router
from app.api.telemetry import Telemetry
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
        if app.state.settings.api_key is None:
            manager = nullcontext(RAGRuntime(reason="api_key_not_configured"))
        else:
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
        version="0.2.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.documents_lock = Lock()
    app.state.settings = settings if settings is not None else Settings()
    app.state.runtime = inactive
    app.state.telemetry = Telemetry()
    app.add_middleware(
        RequestGuard, settings=app.state.settings, telemetry=app.state.telemetry
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation report may echo input and extra fields.
        return JSONResponse(status_code=422, content={"detail": "invalid_request"})

    app.include_router(health_router)
    for router in (ask_router, ingest_router, documents_router, metrics_router):
        app.include_router(router, dependencies=[Security(api_key)], responses=ERRORS)

    return app


app = create_app()
