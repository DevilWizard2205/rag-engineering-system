"""Live development checks. No Chroma access, holdout input or saved results."""
import argparse
from types import SimpleNamespace

from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline


FIRST = "Cedar library opens at noon."
SECOND = "Maple museum closes at six."
QUERY = "When does Cedar library open?"
BOTH = "When does Cedar library open and when does Maple museum close?"
CASES = [
    ("missing", QUERY, FIRST, FIRST + " [S1]"),
    ("uncited tail", BOTH, FIRST + " [S1] " + SECOND, FIRST + " [S1] " + SECOND + " [S2]"),
    ("extra source", QUERY, FIRST + " [S1][S2]", FIRST + " [S1]"),
    ("unsupported time", QUERY, "Cedar library opens at midnight.", None),
]


class FixedRetriever:
    def search(self, **kwargs):
        return [(SimpleNamespace(text=text), 1.0) for text in (FIRST, SECOND)]


class FixedDraft:
    """Supply exactly one fixed draft, then forward repair to the live model."""
    def __init__(self, draft, live):
        self.draft = draft
        self.live = live
        self.calls = 0
        self.plan = None

    def generate(self, prompt):
        self.calls += 1
        if self.calls == 1:
            return self.draft
        if self.calls > 2:
            raise AssertionError("More than one repair")
        self.plan = self.live.generate(prompt)
        return self.plan


def check(live, *, unsupported_only=False):
    cases = [case for case in CASES if case[3] is None] if unsupported_only else CASES
    passed = 0
    for name, query, draft, expected in cases:
        generator = FixedDraft(draft, live)
        pipeline = RAGPipeline(
            FixedRetriever(), generator,
            evidence_verifier=EvidenceVerifier(live), citation_repair=True,
        )
        row = pipeline.ask(query)
        repair = row.get("repair", {})
        if expected is None:
            ok = row["abstained"] and repair.get("status") in ("declined", "rejected")
        else:
            ok = (row["answer"] == expected and repair.get("status") == "accepted"
                  and row["verification_status"] == "supported" and not row["abstained"])
        passed += int(ok)
        print(name, "PASS" if ok else "FAIL", flush=True)
        print("  Initial:", repair.get("initial", {}).get("abstention_reason"))
        print("  Repair:", repair.get("status"), "| Final reason:", row["abstention_reason"])
        print("  Answer:", row["answer"])
        # Fixed synthetic data only. Keep raw responses out of the application logs.
        if generator.plan is not None and (unsupported_only or not ok):
            print("  Source selection:", repr(generator.plan)[:250])
        if row["verification_error"]:
            print("  Technical error:", row["verification_error"])
    print(f"Passed: {passed}/{len(cases)}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    from app.generation.nemotron_llm import NemotronLLM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unsupported-only", action="store_true",
                        help="Run only unsupported claims and display the raw source selection")
    args = parser.parse_args()
    raise SystemExit(check(NemotronLLM(temperature=0.0), unsupported_only=args.unsupported_only))
