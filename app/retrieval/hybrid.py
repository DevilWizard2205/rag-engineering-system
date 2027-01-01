from threading import Lock

from app.indexing.chunk_store import IndexedChunkStore
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.index_errors import EmptyIndex, IndexUnavailable
from app.retrieval.rrf import ReciprocalRankFusion
from app.retrieval.reranker import CrossEncoderReranker


class HybridRetriever:

    def __init__(
        self,
        vector_store,
        embedding_model,
        chunks=None,
        rrf_k: int = 60,
        reranker_model: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ):
        self._index_lock = Lock()
        self._unavailable = False
        self.vector_store = vector_store
        self.embedding_model = embedding_model

        # If chunks were supplied, use them.
        # Otherwise recover them from persistent ChromaDB.
        if chunks is None:
            chunk_store = IndexedChunkStore(vector_store)
            chunks = chunk_store.load_chunks()

        self.chunks = chunks

        self.bm25 = BM25Retriever(self.chunks)

        self.rrf = ReciprocalRankFusion(
            k=rrf_k
        )

        self.reranker = CrossEncoderReranker(
            model_name=reranker_model
        )

    def add_chunks(self, chunks):
        """Keep live lexical candidates in sync with a successful dense write."""
        from app.indexing.indexer import Indexer

        with self._index_lock:
            if self._unavailable:
                raise IndexUnavailable()
            combined = self.chunks + chunks
            updated_bm25 = BM25Retriever(combined)
            Indexer(self.embedding_model, self.vector_store).index_chunks(chunks)
            self.chunks = combined
            self.bm25 = updated_bm25

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        """Publish a fresh BM25 index only after confirming the persistent delete."""
        with self._index_lock:
            if self._unavailable:
                raise IndexUnavailable()
            targets = set(chunk_ids)
            remaining = [chunk for chunk in self.chunks if chunk.id not in targets]
            if not targets or len(remaining) + len(targets) != len(self.chunks):
                self._unavailable = True
                raise IndexUnavailable()

            # BM25Okapi cannot initialize an empty corpus. Build before mutating
            # Chroma so a tokenizer failure leaves both indexes intact.
            replacement = BM25Retriever(remaining) if remaining else None
            try:
                self.vector_store.delete_chunks(chunk_ids)
            except Exception as exc:
                # The write may have committed before we lost its acknowledgement.
                # Block even queries that captured a reference to this retriever.
                self._unavailable = True
                raise IndexUnavailable() from exc

            self.chunks = remaining
            self.bm25 = replacement
            return len(remaining)

    def search(
        self,
        query: str,
        retrieval_top_k: int = 10,
        final_top_k: int = 5,
    ):
        # Release the lock before the remote generation and verification steps.
        with self._index_lock:
            if self._unavailable:
                raise IndexUnavailable()
            if self.bm25 is None:
                raise EmptyIndex()
            return self._search(query, retrieval_top_k, final_top_k)

    def _search(self, query, retrieval_top_k, final_top_k):
        # -------------------------
        # BM25 retrieval
        # -------------------------
        bm25_results = self.bm25.search(
            query,
            top_k=retrieval_top_k,
        )

        bm25_ranking = [
            chunk.id
            for chunk, score in bm25_results
        ]

        # -------------------------
        # Dense retrieval
        # -------------------------
        query_embedding = (
            self.embedding_model.embed_text(query)
        )

        dense_results = self.vector_store.search(
            query_embedding,
            top_k=retrieval_top_k,
        )

        dense_ranking = dense_results["ids"][0]

        # -------------------------
        # RRF fusion
        # -------------------------
        fused_results = self.rrf.fuse(
            ranked_lists=[
                bm25_ranking,
                dense_ranking,
            ],
            top_k=retrieval_top_k,
        )

        # -------------------------
        # Convert IDs back to chunks
        # -------------------------
        chunk_lookup = {
            chunk.id: chunk
            for chunk in self.chunks
        }

        candidate_chunks = [
            chunk_lookup[chunk_id]
            for chunk_id, score in fused_results
            if chunk_id in chunk_lookup
        ]

        # -------------------------
        # Cross-encoder reranking
        # -------------------------
        reranked_results = self.reranker.rerank(
            query=query,
            chunks=candidate_chunks,
            top_k=final_top_k,
        )

        return reranked_results