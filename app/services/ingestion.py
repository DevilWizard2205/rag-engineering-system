"""Turn a single local upload into stable, path-independent chunks."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ingestion.chunking.chunk import Chunk
from app.ingestion.chunking.recursive import RecursiveChunker
from app.ingestion.loader import DocumentLoader


CHUNK_SIZE = 500
MAX_CHUNKS = 2048


class InvalidDocument(ValueError):
    pass


class UnsupportedDocument(InvalidDocument):
    pass


class DocumentTooLarge(InvalidDocument):
    pass


def prepare_chunks(filename: str, data: bytes) -> list[Chunk]:
    if not filename.strip() or len(filename) > 255 or re.search(r"[/\\:\x00-\x1f]", filename):
        raise InvalidDocument("invalid_filename")

    extension = Path(filename).suffix.lower()
    if extension not in {".txt", ".md", ".html", ".pdf"}:
        raise UnsupportedDocument("unsupported_file_type")
    if not data:
        raise InvalidDocument("empty_document")
    if extension == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise InvalidDocument("invalid_document")
    elif b"\x00" in data or data.startswith(b"%PDF-"):
        raise InvalidDocument("invalid_document")

    # Local loaders need a path. Never create a file named by the client.
    with TemporaryDirectory(prefix="rag-") as directory:
        path = Path(directory) / ("upload" + extension)
        path.write_bytes(data)
        try:
            documents = DocumentLoader().load(str(path))
        except OSError:
            raise
        except Exception as exc:
            raise InvalidDocument("invalid_document") from exc

    if sum(len(doc.text) for doc in documents) > CHUNK_SIZE * MAX_CHUNKS:
        raise DocumentTooLarge("too_much_text")

    # Bind identity to the parser format and exact bytes, including all PDF pages.
    digest = hashlib.sha256(extension.encode() + b"\0" + data).hexdigest()
    document_id = "doc_" + digest
    splitter = RecursiveChunker(chunk_size=CHUNK_SIZE)
    chunks = []
    for document in documents:
        for part in splitter.chunk(document):
            # A corpus with no word tokens cannot initialize the lexical index.
            if not re.search(r"\w", part.text):
                continue
            if len(chunks) >= MAX_CHUNKS:
                raise DocumentTooLarge("too_many_chunks")
            index = len(chunks)
            metadata = {
                "document_id": document_id,
                "file_name": filename,
                "file_type": document.metadata["file_type"],
                "chunk_index": index,
                "content_hash": document.content_hash,
            }
            if "page" in document.metadata:
                metadata["page"] = document.metadata["page"]
            chunks.append(Chunk(
                id=f"{document_id}_chunk_{index}", text=part.text, metadata=metadata,
            ))

    if not chunks:
        raise InvalidDocument("empty_document")
    return chunks
