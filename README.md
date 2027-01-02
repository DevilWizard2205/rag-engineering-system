# RAG Engineering System

A Python pipeline that searches documents, answers questions with numbered citations, and can withhold an answer when the evidence is insufficient. It combines local hybrid search with NVIDIA Nemotron and includes tools to inspect where retrieval, citation selection, or verification failed.

[Quick start](#quick-start) · [Docker](docs/docker.md) · [API security](docs/security.md) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [Detailed results](evaluation/RESULTS.md)

## Example

> **Question** — Which boundaries does recursive splitting try first, in order?
>
> **Answer** — Paragraph boundaries, then line boundaries, then sentence boundaries [S1]

In this [recorded repair](evaluation/RESULTS.md), the original draft had no citation. The repair step added `[S1]`, which points to the first retrieved passage, `chunking_chunk_2`, from [the chunking guide](data/raw/seed/chunking.md). The number is local to one answer. Plain numbers such as `[7]` in a document remain literal text.

## Quick start

Use Python 3.12. Run commands from the repository root. The first model download requires internet access. Indexing, local retrieval, and the offline tests require no NVIDIA key.

### 1. Install in a new environment

```powershell
git clone https://github.com/DevilWizard2205/rag-engineering-system.git
cd rag-engineering-system
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On Linux or macOS, replace the environment creation and activation commands with `python3.12 -m venv .venv` and `source .venv/bin/activate`.

### 2. Index the sample corpus

```powershell
python -m scripts.index_seed_data
python -m evaluation.holdout
```

The [sample corpus](data/raw/seed/) contains 10 Markdown files. On a fresh index, expect 55 chunks and validation of 50 questions. Validation checks the reference passages without running generation. The index lives under `data/chroma/`. Keep this collection separate from custom documents when reproducing the benchmark.

### 3. Try local retrieval

Run the following in a Python session from the repository root.

```python
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import ChromaVectorStore

retriever = HybridRetriever(
    vector_store=ChromaVectorStore(),
    embedding_model=EmbeddingModel(),
)
query = "What is hybrid retrieval?"
for chunk, score in retriever.search(query, retrieval_top_k=10, final_top_k=5):
    print(chunk.id, round(score, 3), chunk.text[:100])
```

### 4. Generate a cited answer

For a new checkout, copy the template to `.env` and set `NVIDIA_API_KEY` there. Keep the key private. Live generation sends the question and retrieved text to NVIDIA. Use documents you are authorized to share with the service.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

After setting the key, run the [single-question demo](scripts/test_rag_nemotron.py).

```powershell
python -m scripts.test_rag_nemotron
```

The demo uses the OpenAI Python client with NVIDIA's endpoint. It prints the answer, citations, scores, abstention decision, and ranked sources. Its default checks cover source numbers and confidence. For claim-level verification, reuse the retriever and query from step 3 with the key configured.

```python
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.nemotron_llm import NemotronLLM
from app.generation.pipeline import RAGPipeline

llm = NemotronLLM()
pipeline = RAGPipeline(
    retriever=retriever,
    llm=llm,
    evidence_verifier=EvidenceVerifier(llm),
    citation_repair=False,
)
result = pipeline.ask(query)
print(result["answer"])
print(result["verification_checks"], result["abstention_reason"])
```

## Local API

For a containerized setup, follow the [Docker guide](docs/docker.md). It covers a CPU-only build, isolated persistence checks, local startup and optional image publishing. The container has its own empty index on first use.

### Configure API access

The API requires its own `RAG_API_KEY` for queries, document operations and metrics. `NVIDIA_API_KEY` is a separate provider credential. The CLI and offline tests need no service key.

For an existing checkout, update dependencies once with `python -m pip install -r requirements.txt`. Generate a private key in a local terminal. Skip generation if you already configured one.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -c "import secrets; print(secrets.token_urlsafe(32))"
code .env
```

Set `RAG_API_KEY` in the ignored `.env` to the generated value. Keep existing settings. Never paste the key into chat, version control or a provider prompt. Start one local worker.

```powershell
python -m uvicorn app.api.main:app --no-access-log --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs), select **Authorize** and enter only the service key. For the PowerShell examples below, run this once in a second terminal at the repository root with the virtual environment active. The key stays in memory.

```powershell
$key = python -c "from app.core.config import Settings; k=Settings().api_key; print(k.get_secret_value() if k else '')"
if (-not $key) { throw "Set RAG_API_KEY in .env first" }
$headers = @{ "X-API-Key" = $key }
curl.exe -i http://127.0.0.1:8000/health
curl.exe -i http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/v1/documents -Headers $headers
```

| Route | Result | Meaning |
| --- | --- | --- |
| `GET /health` | 200 | FastAPI can respond. |
| `GET /ready` | 200 | The local query pipeline initialized. |
| `GET /ready` | 503, `api_key_not_configured` | Set `RAG_API_KEY` locally and restart the API. |
| `GET /ready` | 503, `missing_api_key` | Set `NVIDIA_API_KEY` in the environment or the root `.env`. |
| `GET /ready` | 503, `empty_index` | The API collection has no chunks. This is expected on a fresh installation with a key. |
| `GET /ready` | 503, `initialization_failed` | Check the startup log for the error type. Verify storage permissions and local model availability. |

The [runtime](app/services/runtime.py) initializes at startup or on the first successful upload with a key. The first model load may download weights. The process reuses the query pipeline across requests and releases its clients on shutdown. Probes report local state without querying NVIDIA. A ready response does not verify that NVIDIA accepts the key. Restart after changing settings or indexing data externally.

The API reads [settings](app/core/config.py) at startup. Process environment variables override the root `.env` file. See [.env.example](.env.example) for optional settings. Keep an existing `.env`. For example, set `RAG_SERVICE_NAME` to change the service name returned by the health check.

The API uses `data/api_chroma/` and collection `rag_api_chunks` by default. It rejects paths inside the seed index at `data/chroma/`. The sample indexing command fills only the benchmark collection. The CLI and evaluation scripts retain their existing defaults.

### Index a document

Use **POST /v1/ingest** in [Swagger UI](http://127.0.0.1:8000/docs). Select **Try it out**, choose a file and click **Execute**. For the hybrid retrieval example below, upload the retrieval guide from the sample corpus. The following PowerShell commands do the same thing.

```powershell
"X-API-Key: $key" | curl.exe -i -H "@-" -F "file=@data/raw/seed/retrieval.md" http://127.0.0.1:8000/v1/ingest
curl.exe -i http://127.0.0.1:8000/ready
```

| HTTP status | Meaning |
| --- | --- |
| 201 | Indexed a new document. The response includes its ID, chunk count, local readiness and trace ID. |
| 200 | Already indexed. Identical bytes and file extension count as one document even after renaming. Changing the content creates a separate document. |
| 413 | Exceeded the file limit (10 MiB by default), 1,024,000 extracted characters or 2,048 chunks. |
| 415 / 422 | Unsupported extension, invalid upload or no searchable text. |
| 500 / 503 | Indexing failed or the runtime is unavailable. Check the local server log and readiness response. |

Send one multipart field named `file`. Use UTF-8 text, Markdown, HTML or a PDF with extractable text (extensions `.txt`, `.md`, `.html`, `.pdf`). The API persists chunk text, filename, metadata and embeddings locally. It discards the temporary file after extraction. Indexing makes no NVIDIA generation calls. The NVIDIA key enables queries after indexing. With only the service key, indexing works and readiness reports `missing_api_key` until you set the key and restart.

Use one local worker and trusted documents. The write lock and BM25 refresh are process-local. A body limit applies before multipart parsing. Separate file and text limits apply after parsing. File parsers run inside the service process.

### Manage indexed documents

| Endpoint | What it does |
| --- | --- |
| `GET /v1/documents?offset=0&limit=50` | Lists each upload once, sorted by filename and then ID. The limit is 1–100 documents. |
| `GET /v1/documents/{document_id}` | Shows the original filename, file type, chunk count, ordered chunk IDs and PDF page numbers where available. |
| `DELETE /v1/documents/{document_id}` | Permanently removes the indexed copy of that document. Returns `deleted_chunks` and `ready`. The original file on your computer stays intact. |

Use a `document_id` from ingestion or the document list. Two versions with the same filename can have different IDs. Match a citation's `chunk_id` against the detail response to locate the passage. Document management works without an NVIDIA key and never sends document text to a provider.

```powershell
$api = "http://127.0.0.1:8000/v1"
$page = Invoke-RestMethod "$api/documents" -Headers $headers
$page.documents | Format-Table document_id, file_name, file_type, chunk_count
```

**Try deletion in an isolated index.** Start the following server in a fresh PowerShell terminal with the project environment active. The temporary index uses its own directory. Close that terminal after testing to discard the environment override.

```powershell
$env:RAG_CHROMA_DIR = Join-Path $env:TEMP ("rag-docs-" + [guid]::NewGuid())
python -m uvicorn app.api.main:app --no-access-log --port 8001
```

In [the isolated Swagger UI](http://127.0.0.1:8001/docs), upload a disposable file, list documents, inspect its ID, and delete just that ID. Expect 200 on deletion and 404 on a repeat lookup or delete. Invalid IDs or pagination return 422. With an NVIDIA key configured, deleting the last file puts `/ready` and `/v1/ask` into `503 empty_index`. Uploading again restores local readiness. Without an NVIDIA key, readiness keeps reporting `missing_api_key`.

The API serializes uploads and deletions in one process. It prepares BM25 for the remaining chunks before deleting the selected Chroma IDs. A query that already retrieved evidence can finish using it. If a live deletion cannot be confirmed, queries stop until restart. Inspect the local index after restarting. Listing scans chunk metadata before paging, which suits a small local collection. Keep the service on loopback.

### Ask a question

Open `POST /v1/ask` in [Swagger UI](http://127.0.0.1:8000/docs) and choose **Try it out**. The only input is `query`, a string of 1 to 2,000 characters after trimming outer whitespace. The server controls retrieval and verification settings. A ready pipeline can send the question and matching passages to NVIDIA.

```json
{"query": "What is hybrid retrieval?"}
```

Use the same PowerShell session where you set `$headers`.

```powershell
$body = @{ query = "What is hybrid retrieval?" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/v1/ask -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

| HTTP status | Meaning |
| --- | --- |
| 200 | Read `abstained` to distinguish a cited answer from a decision to withhold it. |
| 422 | Check for an empty or oversized question, non-string input, malformed JSON or extra fields. |
| 503 | Check `/ready`. With the key configured and an empty API index, expect `{"detail":"empty_index"}`. |
| 500 / 502 / 504 | Internal failure, generation or verification failure, or timeout. Treat these as technical errors. |

An empty API index is expected before ingestion. A whitespace-only query still returns 422. Neither case calls NVIDIA. Keep the service bound to loopback.

For an answer, each entry in `citations` maps the original marker number to its chunk ID and reranker score. For example, `[S3]` keeps number 3 even if it is the only citation. An abstention has a reason, an empty citation list, and null values for `answer` and `confidence`. Retrieval confidence remains available. The response omits raw drafts, the prompt, the context and chunk metadata. The scores are heuristics.

The server issues an `X-Trace-ID` response header. A 200 body includes the same `trace_id`, pipeline time in `latency_ms`, and the verification outcome. The [offline tests](tests/test_api_ask.py) exercise both decisions without external calls.

### Monitor the service

Use `Invoke-RestMethod http://127.0.0.1:8000/metrics -Headers $headers` to see Prometheus counters and duration histograms. A 401 means the service key was missing or invalid. A 413 indicates a size limit. A 429 includes a `Retry-After` header in seconds.

See [API security and observability](docs/security.md) for request budgets, trace IDs, logging and operational limits.

## How it works

```mermaid
flowchart TD
    D[PDF, Markdown, HTML or text] --> C[Load and split into chunks]
    C --> V[ChromaDB vectors and passages]
    V --> B[BM25 keyword search]
    V --> E[Dense vector search]
    Q[Question] --> B
    Q --> E
    B --> F[Reciprocal Rank Fusion]
    E --> F
    F --> R[Cross-encoder reranking]
    R --> G[Nemotron with top 5 passages]
    G --> X[Citation checks and optional evidence verification]
    X --> A[Cited answer or abstention]
```

| Stage | Implementation |
| --- | --- |
| [Ingestion](app/ingestion/) | Text extraction, metadata, content hashes, and fixed-size, sentence, or recursive chunking |
| [Indexing](app/indexing/) | Persistent upserts by chunk ID. The seed script uses a 500-character recursive splitter. |
| [Retrieval](app/retrieval/hybrid.py) | BM25 over recovered text plus `all-MiniLM-L6-v2` embeddings. Rank fusion selects up to 10 candidates. |
| [Reranking](app/retrieval/reranker.py) | `cross-encoder/ms-marco-MiniLM-L-6-v2` scores question-passage pairs and keeps the top 5. |
| [Generation](app/generation/pipeline.py) | `nvidia/nemotron-3.5-lightning-30b-a3b` generates a draft from numbered passages. |
| [Verification](app/generation/evidence_verifier.py) | Optional model review checks relevance, support, and attribution. Local checks validate quoted excerpts against their passages. |

With verification enabled, the verifier decides whether a validly cited draft passes. The composite confidence score remains diagnostic. Without a verifier, the pipeline uses a confidence threshold. These scores are heuristic.

[Optional citation repair](app/generation/citation_repair.py) makes at most one source-selection attempt for an eligible failure. Python attaches the proposed markers to the existing sentences and reruns verification. Repair requires a verifier and defaults to off.

## Evaluation

The [development set](evaluation/golden_questions.json) and [holdout v1](evaluation/holdout_v1.json) each contain 50 synthetic questions over the same corpus. Holdout v1 includes 30 answerable questions and 20 expected abstentions.

| Holdout v1 measure | Result |
| --- | ---: |
| At least one expected passage in the top five | 29/30 (96.7%) |
| All expected passages in the top five | 23/30 (76.7%) |
| Answer-or-abstain agreement, original | 43/50 (86%) |
| Answer-or-abstain agreement, paired repair replay | 46/50 (92%) |

**What the replay revealed.** Three of five eligible refusals became answers. Two of the three had full citation support on review. In the third, the verifier accepted a timing recommendation citing a passage about rankings and scores. The replay added nine model calls and 18.49 seconds in total. Repair remains experimental.

Agreement measures the decision to answer or abstain. Overall factual accuracy was not measured. The replay reused the saved drafts and passages, and these examples informed development. See the [evaluation protocol](evaluation/HOLDOUT.md) and [case-by-case review](evaluation/RESULTS.md).

### Orlo v1 · retrieval on a new domain

[Orlo v1](docs/orlo.md) adds 40 fictional island handbook passages and 50 questions. On the 30 answerable questions, reranked hybrid search found at least one reference in the top five for **30/30**, and every reference for **28/30**. Dense search also reached 28/30 complete results and had slightly higher mean recall. Only 8 of 10 multi-passage questions had complete evidence with either method. These are retrieval scores. Live generation and human grading are separate steps.

Rescore the [saved rankings](evaluation/day8/baseline.json) without downloading models or calling NVIDIA.

```powershell
python -m evaluation.day8 --baseline
```

### Orlo v1 · when to abstain

On the same 50 synthetic questions, a check using just the question and cited passages raised **answer-or-abstain agreement from 39/50 (78%) to 43/50 (86%)**. It prevented five missed abstentions and withheld one additional answer to an answerable question. A stricter verifier that also read the draft scored 23/50 (46%).

These [paired comparisons](docs/orlo.md#answerability-replay) reused one saved run. They measure the decision to answer or abstain. Factual accuracy remains unmeasured. Both experiments run separately from the API.

### Run checks

The offline suite covers the API, settings, citation checks, repair and evaluation. It requires no model downloads or API keys. Some older `test_*.py` files run live demos on import, so use the explicit test runner below.

```powershell
python -m scripts.run_offline_tests
```

For the original live holdout, configure the NVIDIA key and index the seed corpus first. Both commands below can make API calls. Completed cases are checkpointed under `evaluation/results/` and can be resumed with the same command.

```powershell
python -m evaluation.holdout --run
python -m evaluation.compare_repair --run
```

## Roadmap

Planned work includes evaluation on independently labeled documents and a browser interface for inspecting sources.
