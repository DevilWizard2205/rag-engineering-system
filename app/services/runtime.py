"""Build one query pipeline per FastAPI lifespan, without import-time model loads."""

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline
from app.ingestion.chunking.chunk import Chunk


logger = logging.getLogger(__name__)
UnavailableReason = Literal[
    "not_started", "api_key_not_configured", "missing_api_key", "empty_index", "initialization_failed"
]


@dataclass(frozen=True)
class RAGRuntime:
    pipeline: RAGPipeline | None = None
    reason: UnavailableReason | None = None
    # After the last delete, reuse the clients and models owned by this lifespan.
    idle_pipeline: RAGPipeline | None = None

    def __post_init__(self):
        if (self.pipeline is None) == (self.reason is None):
            raise ValueError("Supply either a pipeline or an unavailable reason")
        if self.idle_pipeline is not None and self.reason != "empty_index":
            raise ValueError("Only an empty index can retain an idle pipeline")

    @property
    def loaded_pipeline(self) -> RAGPipeline | None:
        return self.pipeline if self.pipeline is not None else self.idle_pipeline


RuntimeFactory = Callable[[Settings], AbstractContextManager[RAGRuntime]]


def _open_store(settings: Settings):
    from app.retrieval.vector_store import ChromaVectorStore

    return ChromaVectorStore(
        collection_name=settings.chroma_collection,
        persist_directory=str(settings.chroma_dir),
    )


@contextmanager
def document_store(settings: Settings, current: RAGRuntime):
    """Borrow a live store or briefly open local storage without loading models."""
    pipeline = current.loaded_pipeline
    if pipeline is not None:
        yield pipeline.retriever.vector_store
    elif current.reason in {"missing_api_key", "empty_index"}:
        with closing(_open_store(settings)) as store:
            yield store
    else:
        raise RuntimeError("Storage unavailable")


def _load_retriever(settings: Settings, store, *, chunks=None):
    # Delay importing the ML stack until the index contains data.
    from app.retrieval.embeddings import EmbeddingModel
    from app.retrieval.hybrid import HybridRetriever

    return HybridRetriever(
        vector_store=store,
        chunks=chunks,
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

    return _build_runtime(settings, _load_retriever(settings, store), resources)


def _build_runtime(settings: Settings, retriever, resources: ExitStack) -> RAGRuntime:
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


def _already_indexed(store, chunks: list[Chunk]) -> bool:
    ids = store.collection.get(
        where={"document_id": chunks[0].metadata["document_id"]}, include=[]
    )["ids"]
    if ids and set(ids) != {chunk.id for chunk in chunks}:
        raise RuntimeError("Incomplete document in index")
    return bool(ids)


def index_document(
    settings: Settings, current: RAGRuntime, resources: ExitStack, chunks: list[Chunk]
) -> tuple[RAGRuntime, bool]:
    """Caller holds the document lock. Return the runtime and whether we wrote."""
    pipeline = current.loaded_pipeline
    if pipeline is not None:
        retriever = pipeline.retriever
        if _already_indexed(retriever.vector_store, chunks):
            return current, False
        retriever.add_chunks(chunks)
        if current.pipeline is None:
            return RAGRuntime(pipeline=pipeline), True
        return current, True

    if current.reason not in {"missing_api_key", "empty_index"}:
        raise RuntimeError("Storage unavailable")

    from app.indexing.indexer import Indexer

    with ExitStack() as pending:
        store = _open_store(settings)
        pending.callback(store.close)
        duplicate = _already_indexed(store, chunks)
        if settings.nvidia_api_key is None:
            # Allow local indexing without a provider key or a reranker.
            if not duplicate:
                from app.retrieval.embeddings import EmbeddingModel

                model = EmbeddingModel(model_name=settings.embedding_model)
                Indexer(model, store).index_chunks(chunks)
            return current, not duplicate

        # Prepare the pipeline before the first write. On failure, release both
        # clients and leave the old readiness state in place for a retry.
        from app.indexing.chunk_store import IndexedChunkStore

        existing = IndexedChunkStore(store).load_chunks()
        combined = existing if duplicate else existing + chunks
        retriever = _load_retriever(settings, store, chunks=combined)
        updated = _build_runtime(settings, retriever, pending)
        if not duplicate:
            Indexer(retriever.embedding_model, store).index_chunks(chunks)
        resources.callback(pending.pop_all().close)
        return updated, not duplicate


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
