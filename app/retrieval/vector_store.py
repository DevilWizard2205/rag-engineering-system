import chromadb

from app.ingestion.chunking.chunk import Chunk


class ChromaVectorStore:

    def __init__(
        self,
        collection_name: str = "rag_chunks",
        persist_directory: str = "data/chroma",
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name
            )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        # Older Chroma clients do not expose close().
        close = getattr(self.client, "close", None)
        if close is not None:
            close()

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ):

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings"
            )

        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """Delete only the explicitly selected IDs and verify the write."""
        if not chunk_ids:
            raise ValueError("Cannot delete an empty selection")
        self.collection.delete(ids=chunk_ids)
        if self.collection.get(ids=chunk_ids, include=[])["ids"]:
            raise RuntimeError("Deletion was incomplete")

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ):

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
