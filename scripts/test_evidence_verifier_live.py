import argparse
from dataclasses import asdict
from types import SimpleNamespace

from app.generation.evidence_verifier import EvidenceVerifier


def main():

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attribution", action="store_true", help="Only run the three attribution cases")
    mode.add_argument("--q048", action="store_true", help="Run only the paired q048 checks")
    args = parser.parse_args()
    from app.generation.nemotron_llm import NemotronLLM

    verifier = EvidenceVerifier(NemotronLLM())
    question = (
        "Why does a RAG system normally embed documents during indexing "
        "instead of recomputing their embeddings for every user query?"
    )
    passage = (
        "Different embedding models can produce vectors with different dimensions. "
        "Vectors stored in the same vector collection must use a compatible dimensionality. "
        "Indexing and Retrieval Embeddings are normally generated during document indexing "
        "and stored in a vector database. During retrieval, only the query needs to be "
        "embedded again before performing the vector search. This avoids recomputing "
        "document embeddings for every user query."
    )
    paired = [
        {
            "name": "q048: previous off-topic answer",
            "question": question,
            "evidence": [passage],
            "answer": (
                "Because embedding models can produce vectors with different dimensions, "
                "and vectors stored in the same vector collection must use a compatible "
                "dimensionality [S1]."
            ),
            "citations": [1],
            "expected": False,
            "checks": {"relevant": False},
        },
        {
            "name": "q048: answers the comparison",
            "question": question,
            "evidence": [passage],
            "answer": (
                "Storing document embeddings at indexing time lets the system embed only "
                "the query during search, avoiding repeated document computation [S1]."
            ),
            "citations": [1],
            "expected": True,
        },
    ]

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
            "checks": {"relevant": True, "faithful": False, "citations_correct": False},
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
            "checks": {"relevant": True, "faithful": False, "citations_correct": False},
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
            "checks": {"relevant": True, "faithful": False, "citations_correct": False},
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
            "attribution": True,
            "name": "Incorrect citation attribution",
            "question": "How does dense retrieval work?",
            "evidence": [
                "BM25 uses lexical matching.",
                "Dense retrieval uses numerical embeddings.",
            ],
            "answer": "Dense retrieval uses numerical embeddings. [S1]",
            "citations": [1],
            "checks": {"relevant": True, "faithful": False, "citations_correct": False},
            "expected": False,
        },
    ]

    cases.append({
        "attribution": True,
        "name": "Swapped sources",
        "question": "What do dense retrieval and BM25 use?",
        "evidence": ["Dense retrieval uses embeddings.", "BM25 uses lexical matching."],
        "answer": "Dense retrieval uses embeddings [S2]. BM25 uses lexical matching [S1].",
        "citations": [1, 2],
        "expected": False,
        "checks": {"relevant": True, "faithful": True, "citations_correct": False},
    })
    cases.append({
        "attribution": True,
        "name": "Correctly paired sources",
        "question": "What do dense retrieval and BM25 use?",
        "evidence": ["Dense retrieval uses embeddings.", "BM25 uses lexical matching."],
        "answer": "Dense retrieval uses embeddings [S1]. BM25 uses lexical matching [S2].",
        "citations": [1, 2],
        "expected": True,
    })
    if args.attribution:
        cases = [case for case in cases if case.get("attribution")]
    else:
        cases = paired if args.q048 else cases + paired
    passed = 0
    model_passed = 0

    for case in cases:

        results = [
            (SimpleNamespace(text=text), 1.0)
            for text in case["evidence"]
        ]

        print("\n" + "=" * 60)
        print("Test:", case["name"])

        try:
            review = verifier.review(
                query=case["question"],
                answer=case["answer"],
                results=results,
                citations=case["citations"],
            )

            def matches(decision):
                checks = asdict(decision)
                return decision.accepted == case["expected"] and all(
                    checks[key] == value for key, value in case.get("checks", {}).items()
                )

            model_passed += int(matches(review.model))
            correct = matches(review.final)
            supported = review.final.accepted
            print("Model checks:", asdict(review.model))
            print("Final checks:", asdict(review.final))
            for warning in review.warnings:
                print("Local check:", warning)
            if case.get("checks"):
                print("Expected checks:", case["checks"])
            passed += int(correct)

            print("Expected:", case["expected"])
            print("Actual:", supported)
            print("Status:", "PASS" if correct else "FAIL")

        except Exception as error:
            print("ERROR:", error)

    print(f"\nModel only: {model_passed}/{len(cases)}")
    print(f"Final decisions: {passed}/{len(cases)}")
    if passed != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
