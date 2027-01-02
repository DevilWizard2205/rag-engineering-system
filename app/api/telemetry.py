"""Per-app Prometheus registry and a single sanitized JSON access event per request."""

import json
import logging
from datetime import datetime, timezone

from prometheus_client import CollectorRegistry, Counter, Histogram


access = logging.getLogger("rag.access")
if not access.handlers:
    access.addHandler(logging.StreamHandler())
access.setLevel(logging.INFO)
access.propagate = False


class Telemetry:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "rag_http_requests", "Completed HTTP requests", ["method", "route", "status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "rag_http_request_duration_seconds", "End-to-end HTTP duration",
            ["method", "route"], buckets=(.01, .05, .1, .25, .5, 1, 2, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.decisions = Counter(
            "rag_query_decisions", "Completed query decisions", ["decision"],
            registry=self.registry,
        )

    def record(self, scope, status: int, seconds: float) -> None:
        # Use only server route templates. Unmatched paths can contain private data.
        route = getattr(scope.get("route"), "path", None) or "unmatched"
        method = scope["method"]
        if method not in {"GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"}:
            method = "OTHER"
        self.requests.labels(method, route, str(status)).inc()
        self.duration.labels(method, route).observe(seconds)
        event = {
            "event": "http_request",
            "time": datetime.now(timezone.utc).isoformat(),
            "trace_id": str(scope["state"]["trace_id"]),
            "method": method,
            "route": route,
            "status": status,
            "duration_ms": round(seconds * 1000, 2),
        }
        decision = scope["state"].get("decision")
        if status == 200 and decision in {"answered", "abstained"}:
            self.decisions.labels(decision).inc()
            event["decision"] = decision
        access.info(json.dumps(event, separators=(",", ":")))
