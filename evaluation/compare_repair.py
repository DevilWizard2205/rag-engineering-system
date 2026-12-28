"""Paired replay of the citation-repair stage on saved holdout v1 drafts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import time
from types import SimpleNamespace

from app.generation.citation_repair import REPAIRABLE, RepairFormatError, propose
from app.generation.citation_validator import CitationValidator
from app.generation.citations import CitationExtractor
from app.generation.evidence_verifier import EvidenceVerifier
from evaluation.holdout import BASE, OUTPUT, QUESTIONS, fingerprint, save, validate

BASELINE = OUTPUT / "run.json"
OUT = BASE / "results" / "repair_replay_v2"
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
CONFIG = {"model": MODEL, "temperature": 0.2, "max_tokens": 2048}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_chunks():
    import chromadb
    db = BASE.parent / "data" / "chroma"
    if not db.is_dir():
        raise ValueError("Local Chroma index is missing.")
    collection = chromadb.PersistentClient(path=str(db)).get_collection("rag_chunks")
    data = collection.get(include=["documents"])
    return dict(zip(data["ids"], data["documents"], strict=True))


def preflight(rows, chunks, baseline):
    validate(rows, read(BASE / "golden_questions.json"), chunks)
    signature = fingerprint({"questions": rows, "chunks": chunks,
                             "top_k": [10, 5], "verification": True})
    if baseline["signature"] != signature:
        raise ValueError("Saved run does not match these questions and indexed passages.")
    saved = baseline["results"]
    if set(saved) != {q["id"] for q in rows}:
        raise ValueError("Expected a complete holdout v1 run.")
    for key, row in saved.items():
        if (row.get("error") or row["verification_status"] == "error"
                or type(row["abstained"]) is not bool
                or row["abstained"] != (row["abstention_reason"] is not None)
                or not isinstance(row["raw_answer"], str)
                or not set(row["retrieved_sources"]) <= chunks.keys()):
            raise ValueError(f"Unusable baseline result for {key}")
    # Eligibility must never depend on the gold label.
    return [q["id"] for q in rows if saved[q["id"]]["abstention_reason"] in REPAIRABLE]


class Meter:
    def __init__(self, llm):
        self.llm = llm
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return self.llm.generate(prompt)


def replay(query, original, chunks, llm):
    # Only source text and order are used by propose and EvidenceVerifier.
    passages = [(SimpleNamespace(text=chunks[key]), None)
                for key in original["retrieved_sources"]]
    meter = Meter(llm)
    start = time.perf_counter()
    result = {"status": "declined", "candidate": None, "citations": []}
    try:
        candidate = propose(meter, query, original["raw_answer"], passages)
        if candidate is not None:
            ids = CitationExtractor().extract(candidate)
            result.update(candidate=candidate, citations=ids)
            validation = CitationValidator().validate(ids, len(passages))
            if not validation["all_valid"]:
                result["status"] = "rejected"
            else:
                review = EvidenceVerifier(meter).review(query, candidate, passages, ids)
                result["checks"] = vars(review.final)
                result["warnings"] = list(review.warnings)
                result["status"] = "accepted" if review.final.accepted else "rejected"
    except RepairFormatError as exc:
        # These fixed messages expose the shape error without logging draft text.
        result.update(status="error", error=type(exc).__name__, detail=str(exc))
    except Exception as exc:
        result.update(status="error", error=type(exc).__name__)
    result.update(calls=meter.calls, seconds=round(time.perf_counter() - start, 4))
    return result


def score(rows, decisions):
    good = sum(q["should_abstain"] == decisions[q["id"]] for q in rows)
    correct = sum(decisions[q["id"]] for q in rows if q["should_abstain"])
    false = sum(decisions[q["id"]] for q in rows if not q["should_abstain"])
    return good, correct, false


def report(rows, saved, attempts, directory):
    before = {key: r["abstained"] for key, r in saved.items()}
    after = before.copy()
    latest = {key: history[-1] for key, history in attempts.items()}
    accepted = {key for key, r in latest.items() if r["status"] == "accepted"}
    for key in accepted:
        after[key] = False
    a, b = score(rows, before), score(rows, after)
    negatives = sum(q["should_abstain"] for q in rows)
    n = len(rows)
    calls = sum(r["calls"] for r in latest.values())
    seconds = sum(r["seconds"] for r in latest.values())
    history = [r for runs in attempts.values() for r in runs]
    lines = [
        "# Citation repair on holdout v1",
        "",
        "Paired replay using the same drafts and retrieved passages. "
        "These questions informed development. Decision agreement measures only whether to abstain.",
        "",
        "| Metric | Original | With repair |",
        "|---|---:|---:|",
        f"| Decision agreement | {a[0]}/{n} ({a[0]/n:.1%}) | {b[0]}/{n} ({b[0]/n:.1%}) |",
        f"| Correct abstentions | {a[1]}/{negatives} | {b[1]}/{negatives} |",
        f"| False abstentions | {a[2]}/{n-negatives} | {b[2]}/{n-negatives} |",
        "",
        f"Decision change {(b[0]-a[0])*100/n:+.1f} percentage points. "
        f"New answers on questions requiring abstention {a[1]-b[1]}.",
        "",
        f"Eligible {len(latest)} | Accepted {len(accepted)} | "
        f"Declined {sum(r['status']=='declined' for r in latest.values())} | "
        f"Rejected {sum(r['status']=='rejected' for r in latest.values())}",
        "",
        f"Added model calls {calls} | Added time {seconds:.2f} s | "
        f"Mean added time per question {seconds/n:.3f} s",
        f"Mean added time per eligible question {seconds/len(latest) if latest else 0:.3f} s",
        f"Original mean latency {mean(r['latency_seconds'] for r in saved.values()):.3f} s",
        f"All replay attempts including errors used {sum(r['calls'] for r in history)} "
        f"model calls and {sum(r['seconds'] for r in history):.2f} s.",
        "",
        "Added cost uses the last completed replay for each question. "
        "Calls count generate() invocations. SDK retries may add requests. "
        "Timing covers repair and verification only.",
        "",
        "Review every accepted answer and its citations manually before reporting correctness.",
        "",
        "| ID | Original reason | Repair | Should abstain | Calls | Added seconds |",
        "|---|---|---|---|---:|---:|",
    ]
    for q in rows:
        key = q["id"]
        if key in latest:
            r = latest[key]
            lines.append(f"| {key} | {saved[key]['abstention_reason']} | {r['status']} | "
                         f"{q['should_abstain']} | {r['calls']} | {r['seconds']:.3f} |")
    text = "\n".join(lines) + "\n"
    (directory / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def build_llm():
    from app.generation.nemotron_llm import NemotronLLM
    return NemotronLLM(model_name=CONFIG["model"], temperature=CONFIG["temperature"],
                       max_tokens=CONFIG["max_tokens"])


def execute(rows, chunks, baseline, directory, live=False, factory=build_llm):
    eligible = preflight(rows, chunks, baseline)
    saved = baseline["results"]
    questions = {q["id"]: q for q in rows}
    code = [Path(__file__), *(BASE.parent / "app" / "generation" / (name + ".py")
            for name in ("citation_repair", "citations", "citation_validator",
                         "evidence_verifier", "nemotron_llm"))]
    signature = fingerprint([baseline, CONFIG, [p.read_text(encoding="utf-8") for p in code]])
    path = directory / "attempts.json"
    state = read(path) if path.exists() else {
        "signature": signature, "config": CONFIG, "baseline": fingerprint(baseline), "attempts": {}
    }
    if state["signature"] != signature:
        raise ValueError("Baseline, code or settings changed. Preserve the previous replay separately.")
    attempts = state["attempts"]
    pending = [key for key in eligible if key not in attempts
               or attempts[key][-1]["status"] == "error"]
    agreed = score(rows, {key: r["abstained"] for key, r in saved.items()})[0]
    print(f"Original decision agreement: {agreed}/{len(rows)}")
    print("Eligible by reason:", dict(Counter(saved[k]["abstention_reason"] for k in eligible)))
    print(f"Eligible: {len(eligible)} | Pending: {len(pending)} | "
          f"Maximum additional model calls this run: {2*len(pending)}")
    if not live:
        print("Validation only. No model calls made.")
        return 0
    llm = factory() if pending else None
    for key in pending:
        result = replay(questions[key]["question"], saved[key], chunks, llm)
        attempts.setdefault(key, []).append(result)
        save(path, state)
        print(key, result["status"], result["calls"], "calls", result["seconds"], "s", flush=True)
        if result["status"] == "error":
            print("Stopped on", result["error"], "at", key)
            if "detail" in result:
                print("Source selection:", result["detail"])
            return 1
    # Labels and reference answers are read for reporting only.
    review = []
    for key in eligible:
        r = attempts[key][-1]
        if r["status"] != "accepted":
            continue
        ids = saved[key]["retrieved_sources"]
        q = questions[key]
        review.append({
            "id": key, "question": q["question"], "should_abstain": q["should_abstain"],
            "reference": q["expected_answer"] or q.get("missing_information"),
            "draft": saved[key]["raw_answer"], "answer": r["candidate"],
            "sources": {f"S{i}": {"id": ids[i-1], "text": chunks[ids[i-1]]}
                        for i in r["citations"]},
        })
    save(directory / "review.json", review)
    report(rows, saved, attempts, directory)
    print("Local report:", directory / "summary.md")
    print("Answers to review:", directory / "review.json")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run or resume repair via Nemotron")
    args = parser.parse_args()
    if not BASELINE.is_file():
        raise SystemExit(f"Missing saved holdout results at {BASELINE}")
    return execute(read(QUESTIONS), load_chunks(), read(BASELINE), OUT, live=args.run)


if __name__ == "__main__":
    raise SystemExit(main())
