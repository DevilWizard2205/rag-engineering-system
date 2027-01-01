"""Executed via stdin only inside the disposable Compose project."""

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from uuid import UUID


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def request(path: str, expected: int, payload: dict | None = None) -> dict:
    method = "GET" if payload is None else "POST"
    body = None if payload is None else json.dumps(payload)
    with closing(HTTPConnection("127.0.0.1", 8000, timeout=45)) as client:
        client.request(method, path, body, {"Content-Type": "application/json"})
        response = client.getresponse()
        require(response.status == expected, f"{path} returned {response.status}")
        data = json.loads(response.read())
        trace = response.getheader("X-Trace-ID")
        require(bool(trace) and UUID(trace).version == 4, f"{path} missing trace")
        if "trace_id" in data:
            require(data["trace_id"] == trace, f"{path} trace mismatch")
        return data


def probe(phase: str, token: str) -> None:
    from app.core.config import Settings
    from app.services.ingestion import prepare_chunks

    settings = Settings()
    require(os.geteuid() != 0, "Container must run as a non-root user")
    require(settings.nvidia_api_key is None, "Smoke test requires a keyless API")
    require(not Path(".env").exists(), "Unexpected dotenv file in image")
    require(request("/health", 200)["status"] == "healthy", "Unhealthy API")
    require(request("/ready", 503)["reason"] == "missing_api_key", "Unexpected readiness")
    request("/v1/ask", 422, {"query": " "})
    ask = request("/v1/ask", 503, {"query": "Smoke test"})
    require(ask["detail"] == "missing_api_key", "Unexpected query response")

    chunks = prepare_chunks("probe.txt", b"Temporary persistence check.")
    document_id = chunks[0].metadata["document_id"]
    cache = Path(os.environ["HF_HOME"]) / "probe.txt"
    listing = request("/v1/documents", 200)
    if phase == "seed":
        require(listing["total"] == 0 and not cache.exists(), "Expected fresh volumes")
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from app.retrieval.vector_store import ChromaVectorStore

        require(torch.version.cuda is None, "Expected the CPU build of PyTorch")
        # Supply a synthetic vector so this check never needs to download weights.
        with closing(ChromaVectorStore(
            collection_name=settings.chroma_collection,
            persist_directory=str(settings.chroma_dir),
        )) as store:
            store.add_chunks(chunks, [[1.0, 0.0]])
        cache.write_text(token, encoding="ascii")
        print("PASS: keyless API, CPU imports, writable Chroma and cache")
    elif phase == "verify":
        require(cache.read_text(encoding="ascii") == token, "Model cache was lost")
        require(listing["total"] == 1, "Expected one saved document")
        require(listing["documents"][0]["document_id"] == document_id, "Wrong document")
        doc = request(f"/v1/documents/{document_id}", 200)
        require(doc["chunks"][0]["chunk_id"] == chunks[0].id, "Wrong chunk")
        print("PASS: document and cache survived container recreation")
    else:
        raise ValueError("Unknown phase")


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].startswith("ragcheck-"):
        raise SystemExit("Run python -m scripts.check_docker from the project root.")
    probe(sys.argv[1], sys.argv[2])
