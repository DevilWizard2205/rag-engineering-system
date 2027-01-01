"""Manage uploaded documents in the API collection, using only chunk metadata."""

import re
from dataclasses import dataclass, field

from app.services.runtime import RAGRuntime


DOCUMENT_ID = r"^doc_[0-9a-f]{64}$"


class DocumentNotFound(LookupError):
    pass


@dataclass(frozen=True)
class ChunkReference:
    chunk_id: str
    chunk_index: int
    page: int | None


@dataclass
class StoredDocument:
    document_id: str
    file_name: str
    file_type: str
    chunks: list[ChunkReference] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def read_documents(store, document_id: str | None = None) -> list[StoredDocument]:
    """Group before paging so a multi-chunk file occupies exactly one row."""
    where = {"document_id": document_id} if document_id is not None else None
    data = store.collection.get(where=where, include=["metadatas"])
    by_id: dict[str, StoredDocument] = {}
    for chunk_id, meta in zip(data["ids"], data["metadatas"], strict=True):
        key = (meta or {}).get("document_id")
        if not isinstance(key, str) or not re.fullmatch(DOCUMENT_ID, key):
            # Only manage files produced by the upload endpoint.
            continue
        index = meta["chunk_index"]
        name, kind, page = meta["file_name"], meta["file_type"], meta.get("page")
        if (
            (document_id is not None and key != document_id)
            or type(index) is not int or index < 0
            or chunk_id != f"{key}_chunk_{index}"
            or not isinstance(name, str) or not name.strip()
            or re.search(r"[/\\:\x00-\x1f]", name)
            or kind not in {"txt", "markdown", "html", "pdf"}
            or (page is not None and (type(page) is not int or page < 1))
        ):
            raise ValueError("Invalid upload metadata")
        if key not in by_id:
            by_id[key] = StoredDocument(key, name, kind)
        doc = by_id[key]
        if (doc.file_name, doc.file_type) != (name, kind):
            raise ValueError("Conflicting document metadata")
        doc.chunks.append(ChunkReference(chunk_id, index, page))

    for doc in by_id.values():
        doc.chunks.sort(key=lambda item: item.chunk_index)
    return sorted(by_id.values(), key=lambda doc: (doc.file_name.casefold(), doc.document_id))


def find_document(store, document_id: str) -> StoredDocument:
    documents = read_documents(store, document_id)
    if not documents:
        raise DocumentNotFound()
    return documents[0]


def delete_document(store, current: RAGRuntime, document: StoredDocument) -> RAGRuntime:
    """The caller holds the same lock as uploads throughout lookup and deletion."""
    ids = [chunk.chunk_id for chunk in document.chunks]
    pipeline = current.loaded_pipeline
    if pipeline is None:
        # Keyless indexing has no in-memory search pipeline to refresh.
        store.delete_chunks(ids)
        return current

    remaining = pipeline.retriever.delete_chunks(ids)
    if remaining == 0:
        return RAGRuntime(reason="empty_index", idle_pipeline=pipeline)
    return current
