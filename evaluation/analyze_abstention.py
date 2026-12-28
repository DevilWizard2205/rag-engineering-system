import json
from pathlib import Path

RESULTS_PATH = Path("evaluation/results/results.json")


def main():
    with RESULTS_PATH.open("r", encoding="utf-8") as file:
        results = json.load(file)

    missed = [
        r for r in results
        if r["should_abstain"] and not r["abstained"]
    ]

    false_abstentions = [
        r for r in results
        if not r["should_abstain"] and r["abstained"]
    ]

    print("\n=== ABSTENTION FAILURE ANALYSIS ===")

    print("Missed abstentions:", len(missed))
    print("False abstentions:", len(false_abstentions))

    for label, cases in [
        ("MISSED ABSTENTIONS", missed),
        ("FALSE ABSTENTIONS", false_abstentions),
    ]:
        print(f"\n=== {label} ===")

        for result in cases:
            print("-" * 60)
            print("ID:", result["id"])
            print("Category:", result["category"])
            print("Question:", result["question"])
            print("Expected answer:", result["expected_answer"])
            print("Generated answer:", result["generated_answer"])
            print("Retrieved:", result["retrieved_sources"])
            print("Citations:", result["citations"])
            print("Retrieval confidence:", result["retrieval_confidence"])
            print("Composite confidence:", result["confidence"])


if __name__ == "__main__":
    main()