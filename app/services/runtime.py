"""Build one query pipeline per FastAPI lifespan, without import-time model loads."""

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline


logger = logging.getLogger(__name__)
UnavailableReason = Literal[
    "not_started", "missing_api_key", "empty_index", "initialization_failed"
]


@dataclass(frozen=True)
class RAGRuntime:
    pipeline: RAGPipeline | None = None
    reason: UnavailableReason | None = None

    def __post_init__(self):
        if (self.pipeline is None) == (self.reason is None):
            raise ValueError("Supply either a pipeline or an unavailable reason")


RuntimeFactory = Callable[[Settings], AbstractContextManager[RAGRuntime]]


def _open_store(settings: Settings):
    from app.retrieval.vector_store import ChromaVectorStore

    return ChromaVectorStore(
        collection_name=settings.chroma_collection,
        persist_directory=str(settings.chroma_dir),
    )


def _load_retriever(settings: Settings, store):
    # Delay importing the ML stack until the index contains data.
    from app.retrieval.embeddings import EmbeddingModel
    from app.retrieval.hybrid import HybridRetriever

    return HybridRetriever(
        vector_store=store,
        embedding_model=EmbeddingModel(model_name=settings.embedding_model),
        rrf_k=settings.rrf_k,
        reranker_model=settings.reranker_model,
    )


def _initialize(settings: Settings, resources: ExitStack) -> RAGRuntime:
    if settings.nvidia_api_key is None:
        return RAGRuntime(reason="missing_api_key")

    store = _open_store(settings)
    resources.callback(store.close)
    # BM25Okapi divides by the number of documents during construction.
    if store.collection.count() == 0:
        return RAGRuntime(reason="empty_index")

    retriever = _load_retriever(settings, store)
    from app.generation.nemotron_llm import NemotronLLM

    llm = NemotronLLM(
        api_key=settings.nvidia_api_key.get_secret_value(),
        model_name=settings.nemotron_model,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )
    resources.callback(llm.close)
    pipeline = RAGPipeline(
        retriever=retriever,
        llm=llm,
        retrieval_top_k=settings.retrieval_top_k,
        final_top_k=settings.final_top_k,
        confidence_threshold=settings.confidence_threshold,
        evidence_verifier=EvidenceVerifier(llm) if settings.verify_evidence else None,
        citation_repair=settings.citation_repair,
    )
    return RAGRuntime(pipeline=pipeline)


@contextmanager
def open_runtime(settings: Settings) -> Iterator[RAGRuntime]:
    """Keep probes available on initialization failure. Never retry per request."""
    with ExitStack() as resources:
        try:
            runtime = _initialize(settings, resources)
        except Exception as exc:
            # Provider exceptions can contain credentials, paths or document text.
            logger.error("RAG initialization failed (%s)", type(exc).__name__)
            runtime = RAGRuntime(reason="initialization_failed")
        if runtime.pipeline is None:
            resources.close()
        yield runtime
