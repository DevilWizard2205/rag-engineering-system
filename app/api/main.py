from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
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
    app.include_router(health_router)

    return app


app = create_app()
