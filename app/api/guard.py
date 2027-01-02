"""Enforce API access, quotas and body limits before FastAPI parses requests."""

from collections import deque
from contextlib import asynccontextmanager
from math import ceil
from secrets import compare_digest
from tempfile import SpooledTemporaryFile
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi.security import APIKeyHeader
from starlette.datastructures import Headers, MutableHeaders, UploadFile
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.schemas.ask import ErrorResponse
from app.api.telemetry import Telemetry
from app.core.config import Settings


PUBLIC_PATHS = {"/health", "/ready", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
FORM_OVERHEAD = 64 * 1024
# FastAPI uses this dependency to declare the header in OpenAPI. The middleware
# authenticates first, before even a malformed multipart form can be parsed.
api_key = APIKeyHeader(name="X-API-Key", scheme_name="ServiceKey",
                       description="Local RAG service key. Never enter the NVIDIA key.")
_TRACE = {"X-Trace-ID": {"schema": {"type": "string", "format": "uuid"}}}
ERRORS = {
    code: {"description": description, "model": ErrorResponse, "headers": _TRACE}
    for code, description in {
        400: "Invalid request framing.",
        401: "Provide one valid X-API-Key header.",
        413: "Request body too large.",
        429: "Request budget exhausted.",
        503: "Service key is unconfigured or the runtime is unavailable.",
    }.items()
}
ERRORS[429]["headers"] = {**_TRACE, "Retry-After": {"schema": {"type": "integer"}}}


class Rejected(Exception):
    def __init__(self, status: int, detail: str, headers: dict[str, str] | None = None):
        super().__init__(detail)
        self.status_code = status
        self.detail = detail
        self.headers = headers


class SlidingWindow:
    """One credential, one bounded 60-second history. Never trust a forwarded IP."""

    def __init__(self, limit: int, clock=monotonic):
        self.limit = limit
        self.clock = clock
        self.timestamps: deque[float] = deque()
        self.lock = Lock()

    def admit(self) -> int:
        """Return zero for admission, otherwise seconds until the next slot."""
        with self.lock:
            now = self.clock()
            while self.timestamps and self.timestamps[0] <= now - 60:
                self.timestamps.popleft()
            if len(self.timestamps) >= self.limit:
                return max(1, ceil(self.timestamps[0] + 60 - now))
            self.timestamps.append(now)
            return 0


def _content_length(headers: Headers, limit: int) -> int | None:
    values = headers.getlist("content-length")
    if not values:
        return None
    value = values[0]
    if (len(values) != 1 or "transfer-encoding" in headers
            or len(value) > 20 or not value.isascii() or not value.isdecimal()):
        raise Rejected(400, "invalid_request")
    if int(value) > limit:
        raise Rejected(413, "request_too_large")
    return int(value)


@asynccontextmanager
async def bounded_body(receive: Receive, declared: int | None, limit: int):
    """Count actual bytes, including chunked bodies, before parsing or side effects."""
    # Keep at most 1 MiB in the spool before rolling over to a temporary file.
    body = UploadFile(file=SpooledTemporaryFile(max_size=1024 * 1024), size=0)
    try:
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                yield None
                return
            part = message.get("body", b"")
            total += len(part)
            if total > limit:
                raise Rejected(413, "request_too_large")
            if declared is not None and total > declared:
                raise Rejected(400, "invalid_request")
            if part:
                await body.write(part)
            if not message.get("more_body", False):
                break
        if declared is not None and total != declared:
            raise Rejected(400, "invalid_request")
        await body.seek(0)
        remaining = total
        finished = False

        async def replay() -> Message:
            nonlocal remaining, finished
            if finished:
                return await receive()
            chunk = await body.read(64 * 1024)
            remaining -= len(chunk)
            finished = remaining == 0
            return {"type": "http.request", "body": chunk, "more_body": not finished}

        yield replay
    finally:
        await body.close()


class RequestGuard:
    def __init__(self, app: ASGIApp, settings: Settings, telemetry: Telemetry):
        self.app = app
        self.settings = settings
        self.telemetry = telemetry
        self.requests = SlidingWindow(settings.rate_limit_per_minute)
        # Scraping must still work when the API has exhausted its request budget.
        self.scrapes = SlidingWindow(settings.rate_limit_per_minute)

    def authorize(self, headers: Headers, path: str) -> None:
        if path in PUBLIC_PATHS:
            return
        key = self.settings.api_key
        if key is None:
            raise Rejected(503, "api_key_not_configured")
        values = headers.getlist("x-api-key")
        if (len(values) != 1 or not values[0].isascii()
                or not compare_digest(values[0], key.get_secret_value())):
            raise Rejected(401, "unauthorized", headers={"WWW-Authenticate": "APIKey"})
        retry = (self.scrapes if path == "/metrics" else self.requests).admit()
        if retry:
            raise Rejected(429, "rate_limited", headers={"Retry-After": str(retry)})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = monotonic()
        trace = uuid4()
        scope.setdefault("state", {})["trace_id"] = trace
        status = None

        async def respond(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                outgoing = MutableHeaders(scope=message)
                outgoing["X-Trace-ID"] = str(trace)
                outgoing["Cache-Control"] = "no-store"
            await send(message)

        try:
            path = scope["path"]
            headers = Headers(scope=scope)
            self.authorize(headers, path)
            limit = (self.settings.max_upload_bytes + FORM_OVERHEAD
                     if path == "/v1/ingest" else self.settings.max_request_bytes)
            declared = _content_length(headers, limit)
            async with bounded_body(receive, declared, limit) as replay:
                if replay is None:
                    status = 499  # Disconnected before the full request arrived.
                    return
                await self.app(scope, replay, respond)
        except Rejected as exc:
            if status is not None:
                raise
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code,
                               headers=exc.headers)(scope, receive, respond)
        except Exception:
            if status is not None:
                raise
            # Unexpected handler failures must not expose a traceback or input.
            await JSONResponse({"detail": "internal_error"}, status_code=500)(
                scope, receive, respond
            )
        finally:
            self.telemetry.record(scope, status or 500, monotonic() - started)
