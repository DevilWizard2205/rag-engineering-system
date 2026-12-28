import json
from pathlib import Path

RESULTS_PATH = Path("evaluation/results/results.json")


def main():
    with RESULTS_PATH.open("r", encoding="utf-8") as file:
        results = json.load(file)

    invalid_citations = []
    missing_citations = []
    valid_citations = []

    for result in results:
        validation = result["citation_validation"]

        if validation["invalid_citations"]:
            invalid_citations.append(result)

        elif not result["citations"]:
            missing_citations.append(result)

        elif validation["all_valid"]:
            valid_citations.append(result)

    print("\n=== CITATION FAILURE ANALYSIS ===\n")

    print("Total questions:", len(results))
    print("Valid citations:", len(valid_citations))
    print("Invalid citations:", len(invalid_citations))
    print("Missing citations:", len(missing_citations))

    for label, cases in [
        ("INVALID CITATIONS", invalid_citations),
        ("MISSING CITATIONS", missing_citations),
    ]:
        print(f"\n=== {label} ===")

        for result in cases:
            print("-" * 60)
            print("ID:", result["id"])
            print("Question:", result["question"])
            print("Category:", result["category"])
            print("Answer:", result["generated_answer"])
            print("Citations:", result["citations"])
            print("Validation:", result["citation_validation"])
            print("Expected abstention:", result["should_abstain"])
            print("Actual abstention:", result["abstained"])
            print("Confidence:", result["confidence"])


if __name__ == "__main__":
    main()