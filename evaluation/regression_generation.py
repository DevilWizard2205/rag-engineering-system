import json
import time
from pathlib import Path

from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.vector_store import ChromaVectorStore
from app.retrieval.hybrid import HybridRetriever
from app.generation.nemotron_llm import NemotronLLM
from app.generation.pipeline import RAGPipeline
from app.generation.evidence_verifier import EvidenceVerifier


QUESTION_IDS = {
    "q006",
    "q015",
    "q028",
    "q036",
    "q037",
    "q043",
    "q048",
}


def main():
    questions = json.loads(
        Path("evaluation/golden_questions.json").read_text(
            encoding="utf-8"
        )
    )

    selected = [
        q for q in questions
        if q["id"] in QUESTION_IDS
    ]

    # Initialize retrieval components
    retriever = HybridRetriever(
        vector_store=ChromaVectorStore(),
        embedding_model=EmbeddingModel(),
    )

    # Initialize LLM and evidence verifier
    llm = NemotronLLM()

    evidence_verifier = EvidenceVerifier(llm)

    pipeline = RAGPipeline(
        retriever=retriever,
        llm=llm,
        evidence_verifier=evidence_verifier,
    )

    results = []

    for index, question in enumerate(selected, start=1):

        print("\n" + "=" * 60)
        print(f"[{index}/{len(selected)}] {question['id']}")
        print("Question:", question["question"])

        start = time.perf_counter()

        try:
            result = pipeline.ask(question["question"])

            elapsed = time.perf_counter() - start

            row = {
                "id": question["id"],
                "question": question["question"],
                "answer": result["answer"],
                "raw_answer": result["raw_answer"],
                "citations": result["citations"],
                "citation_validation": result["citation_validation"],
                "retrieval_confidence": result["retrieval_confidence"],
                "confidence": result["confidence"],
                "verification_status": result["verification_status"],
                "verification_checks": result["verification_checks"],
                "retrieved_sources": [chunk.id for chunk, _ in result["results"]],
                "verification_error": result["verification_error"],
                "abstention_reason": result["abstention_reason"],
                "expected_abstention": question["should_abstain"],
                "abstained": result["abstained"],
                "latency_seconds": round(elapsed, 2),
            }

            print("Answer:", row["answer"])

            if row["abstained"]:
                print("Raw answer:", row["raw_answer"])

            print("Citations:", row["citations"])
            print("Citation validation:", row["citation_validation"])
            print("Retrieval confidence:", row["retrieval_confidence"])
            print("Composite confidence:", row["confidence"])
            print("Verification:", row["verification_status"])
            print("Checks:", row["verification_checks"])
            print("Abstention reason:", row["abstention_reason"])

            if row["verification_error"]:
                print("Verification error:", row["verification_error"])

            print("Expected abstention:", row["expected_abstention"])
            print("Actual abstention:", row["abstained"])
            print("Latency:", row["latency_seconds"], "seconds")

        except Exception as error:

            row = {
                "id": question["id"],
                "error": str(error),
            }

            print("ERROR:", error)

        results.append(row)

    output = Path(
        "evaluation/results/generation_regression_attribution.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nRegression results saved to:", output)


if __name__ == "__main__":
    main()