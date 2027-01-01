"""Local index states that can change while a request waits for retrieval."""


class IndexUnavailable(RuntimeError):
    reason = "initialization_failed"


class EmptyIndex(IndexUnavailable):
    reason = "empty_index"
