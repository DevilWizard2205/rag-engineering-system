# API security and observability

This service is designed for one trusted operator, one process and one replica. Anyone with the service key can query the provider and read or delete all documents in the API index. Keep the server on loopback. Do not put a shared key in a public browser application.

## Credentials

[Set up the service key](../README.md#configure-api-access) before using the API. Generate it with `secrets.token_urlsafe(32)`. The accepted format is 32–128 letters, digits, underscores or hyphens. Keep the service key separate from the provider key. Rotation requires changing the service key, restarting the process or recreating the container, and updating clients. Old keys stop working at restart.

| Access | Endpoints |
| --- | --- |
| Public | Health, readiness, Swagger, ReDoc and OpenAPI |
| One `X-API-Key` header | All `/v1/*` operations and `GET /metrics` |
| Server only | `NVIDIA_API_KEY` authorizes generation and verification |

If the service key is absent the API still serves probes and documentation. Readiness reports `api_key_not_configured` and protected operations return 503. The application skips pipeline startup. With only a service key, local document management works and readiness reports `missing_api_key` until NVIDIA is configured.

A missing, repeated or incorrect client credential returns 401 before body parsing. Do not put credentials in URLs. Swagger accepts the raw service key through **Authorize**. Keep the ignored `.env` private and never expose its contents or unredacted Docker configuration.

## Request limits

| Setting | Default | Scope |
| --- | ---: | --- |
| `RAG_RATE_LIMIT_PER_MINUTE` | 60 | Shared authenticated request budget in a rolling 60-second window |
| `RAG_MAX_REQUEST_BYTES` | 32,768 | Non-upload HTTP body, including JSON formatting |
| `RAG_MAX_UPLOAD_BYTES` | 10,485,760 | Uploaded file bytes |

A metrics scrape uses a separate window of the same size so an operator can still inspect an exhausted API. Probes and documentation consume neither budget. Invalid credentials never consume the authorized user's budget. Authenticated requests consume a slot even if later validation fails. Wait the number of seconds in `Retry-After` on a 429. State resets on process restart and is shared by everyone using that instance.

The server checks Content-Length and counts actual bytes even for chunked transfers. It allows an additional 64 KiB for the multipart envelope. Before parsing, large bodies roll over from memory to temporary storage. A 413 can also mean an extracted text or chunk limit was reached. Existing document checks still apply.

## Read telemetry

Use the response's server-generated `X-Trace-ID` to find its JSON access event. For example, with Docker you can search the logs with `docker compose logs api | Select-String -SimpleMatch $traceId`. Each event records the UTC timestamp, method, route template, status and elapsed milliseconds. Query decisions are recorded only on successful responses. Paths rejected before routing are grouped as `unmatched`.

Start Uvicorn with `--no-access-log` as shown in the README. The Docker image sets this flag. The application access logger omits inputs, documents, raw URLs, headers, IPs, provider replies and exception text. Review infrastructure and third-party logs separately.

The authenticated `/metrics` endpoint exports Prometheus text from a process-local registry. It omits trace IDs and document identifiers from metric labels. A scrape counts after its response completes.

| Metric | Interpretation |
| --- | --- |
| `rag_http_requests_total` | Completed requests by method, route template and status |
| `rag_http_request_duration_seconds` | Duration histogram including request reading and response handling |
| `rag_query_decisions_total` | Answers and abstentions from successful query responses |

The per-answer `latency_ms` field measures pipeline time. Neither latency nor a decision counter measures factual accuracy.

## Limits of this setup

These controls do not provide separate user accounts, tenant isolation, a global spending cap, distributed quotas or protection against connection floods. Before exposing a service to untrusted traffic, add TLS, an identity and authorization layer, upstream connection and request timeouts, and safe handling for untrusted documents. A single question may involve multiple provider calls.
