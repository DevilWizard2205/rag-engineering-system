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


def request(path: str, expected: int, payload: dict | None = None, *, auth=True):
    method = "GET" if payload is None else "POST"
    body = None if payload is None else json.dumps(payload)
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["X-API-Key"] = os.environ["RAG_API_KEY"]
    with closing(HTTPConnection("127.0.0.1", 8000, timeout=45)) as client:
        client.request(method, path, body, headers)
        response = client.getresponse()
        require(response.status == expected, f"{path} returned {response.status}")
        raw = response.read()
        require(os.environ["RAG_API_KEY"].encode() not in raw, "Credential in response")
        data = raw.decode() if path == "/metrics" and expected == 200 else json.loads(raw)
        if expected == 429:
            require(int(response.getheader("Retry-After")) > 0, "Missing retry time")
        trace = response.getheader("X-Trace-ID")
        require(bool(trace) and UUID(trace).version == 4, f"{path} missing trace")
        if isinstance(data, dict) and "trace_id" in data:
            require(data["trace_id"] == trace, f"{path} trace mismatch")
        return data


def check_budget() -> None:
    request("/v1/ask", 429, {"query": "Quota check"})
    metrics = request("/metrics", 200)
    require("rag_http_requests_total" in metrics and 'status="429"' in metrics,
            "Missing request counters")
    print("PASS: authentication, size limits, throttling and protected metrics")


def probe(phase: str, token: str) -> None:
    from app.core.config import Settings
    from app.services.ingestion import prepare_chunks

    settings = Settings()
    require(os.geteuid() != 0, "Container must run as a non-root user")
    require(settings.nvidia_api_key is None, "The smoke test must never use NVIDIA")
    require(not Path(".env").exists(), "Unexpected dotenv file in image")
    require(request("/health", 200, auth=False)["status"] == "healthy", "Unhealthy API")
    require(request("/ready", 503, auth=False)["reason"] == "missing_api_key", "Unexpected readiness")
    request("/v1/documents", 401, auth=False)
    request("/metrics", 401, auth=False)
    request("/v1/ask", 413, {"query": "x" * settings.max_request_bytes})
    request("/v1/ask", 422, {"query": " "})
    ask = request("/v1/ask", 503, {"query": "Smoke test"})
    require(ask["detail"] == "missing_api_key", "Unexpected query response")

    chunks = prepare_chunks("probe.txt", b"Temporary persistence check.")
    document_id = chunks[0].metadata["document_id"]
    cache = Path(os.environ["HF_HOME"]) / "probe.txt"
    listing = request("/v1/documents", 200)
    if phase == "seed":
        require(listing["total"] == 0 and not cache.exists(), "Expected fresh volumes")
        # The fifth authenticated request fills the budget in both phases.
        request("/v1/ask", 422, {"query": ""})
        check_budget()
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
        print("PASS: authenticated API, CPU imports, writable Chroma and cache")
    elif phase == "verify":
        require(cache.read_text(encoding="ascii") == token, "Model cache was lost")
        require(listing["total"] == 1, "Expected one saved document")
        require(listing["documents"][0]["document_id"] == document_id, "Wrong document")
        doc = request(f"/v1/documents/{document_id}", 200)
        require(doc["chunks"][0]["chunk_id"] == chunks[0].id, "Wrong chunk")
        check_budget()
        print("PASS: document and cache survived container recreation")
    else:
        raise ValueError("Unknown phase")


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].startswith("ragcheck-"):
        raise SystemExit("Run python -m scripts.check_docker from the project root.")
    probe(sys.argv[1], sys.argv[2])
