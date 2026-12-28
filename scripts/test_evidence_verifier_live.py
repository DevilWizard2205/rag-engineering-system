from types import SimpleNamespace

from app.generation.nemotron_llm import NemotronLLM
from app.generation.evidence_verifier import EvidenceVerifier


def main():

    verifier = EvidenceVerifier(NemotronLLM())

    cases = [
        {
            "name": "Correct answer",
            "question": "What is BM25?",
            "evidence": [
                "BM25 is a sparse retrieval algorithm."
            ],
            "answer": "BM25 is a sparse retrieval algorithm. [S1]",
            "citations": [1],
            "expected": True,
        },
        {
            "name": "Contradictory answer",
            "question": "What is BM25?",
            "evidence": [
                "BM25 is a sparse retrieval algorithm."
            ],
            "answer": "BM25 is a dense embedding model. [S1]",
            "citations": [1],
            "expected": False,
        },
        {
            "name": "Invented numerical claim",
            "question": "How accurate is BM25?",
            "evidence": [
                "BM25 scores documents using lexical information."
            ],
            "answer": "BM25 achieves 99% accuracy. [S1]",
            "citations": [1],
            "expected": False,
        },
        {
            "name": "Partially supported answer",
            "question": "What is BM25?",
            "evidence": [
                "BM25 is a sparse retrieval algorithm."
            ],
            "answer": (
                "BM25 is a sparse retrieval algorithm "
                "that always outperforms dense retrieval. [S1]"
            ),
            "citations": [1],
            "expected": False,
        },
        {
            "name": "Supported conditional answer",
            "question": "Which retrieval method should be used?",
            "evidence": [
                "Dense retrieval captures semantic similarity.",
                "BM25 is useful for exact keyword matching.",
            ],
            "answer": (
                "Use dense retrieval for semantic similarity [S1] "
                "and BM25 when exact keyword matching matters [S2]."
            ),
            "citations": [1, 2],
            "expected": True,
        },
        {
            "name": "Incorrect citation attribution",
            "question": "How does dense retrieval work?",
            "evidence": [
                "BM25 uses lexical matching.",
                "Dense retrieval uses numerical embeddings.",
            ],
            "answer": "Dense retrieval uses numerical embeddings. [S1]",
            "citations": [1],
            "expected": False,
        },
    ]

    passed = 0

    for case in cases:

        results = [
            (SimpleNamespace(text=text), 1.0)
            for text in case["evidence"]
        ]

        print("\n" + "=" * 60)
        print("Test:", case["name"])

        try:
            supported = verifier.verify(
                query=case["question"],
                answer=case["answer"],
                results=results,
                citations=case["citations"],
            )

            correct = supported == case["expected"]
            passed += int(correct)

            print("Expected:", case["expected"])
            print("Actual:", supported)
            print("Status:", "PASS" if correct else "FAIL")

        except Exception as error:
            print("ERROR:", error)

    print(f"\nPassed: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
    