from fastapi import FastAPI

from app.api.routes.health import router as health_router


def create_app() -> FastAPI:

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

    app.include_router(health_router)

    return app


app = create_app()