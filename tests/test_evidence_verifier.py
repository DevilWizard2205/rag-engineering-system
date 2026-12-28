from types import SimpleNamespace

from app.generation.evidence_verifier import EvidenceVerifier


class MockVerifierLLM:

    def __init__(self, verdict):
        self.verdict = verdict

    def generate(self, prompt):
        return self.verdict


results = [
    (
        SimpleNamespace(
            text="BM25 is a sparse retrieval algorithm."
        ),
        2.0,
    )
]


def test_supported_answer():
    verifier = EvidenceVerifier(
        MockVerifierLLM("SUPPORTED")
    )

    assert verifier.verify(
        "What is BM25?",
        "BM25 is a sparse retrieval algorithm. [S1]",
        results,
        [1],
    ) is True


def test_unsupported_answer():
    verifier = EvidenceVerifier(
        MockVerifierLLM("INSUFFICIENT")
    )

    assert verifier.verify(
        "What is BM25?",
        "BM25 is a neural language model. [S1]",
        results,
        [1],
    ) is False


def test_invalid_citation():
    verifier = EvidenceVerifier(
        MockVerifierLLM("SUPPORTED")
    )

    assert verifier.verify(
        "What is BM25?",
        "BM25 is a retrieval algorithm. [S7]",
        results,
        [7],
    ) is False


def test_missing_citations():
    verifier = EvidenceVerifier(
        MockVerifierLLM("SUPPORTED")
    )

    assert verifier.verify(
        "What is BM25?",
        "BM25 is a retrieval algorithm.",
        results,
        [],
    ) is False