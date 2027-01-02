"""Explicit live run, resumable decisions and an independent manual review queue."""

from collections import Counter
from contextlib import closing
from time import perf_counter

from app.generation.citations import CitationExtractor
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline
from .fixture import MANIFEST, digest, read
from .retrieval import environment, latency, search_index
from .storage import write


GRADES = ("correct", "faithful", "citations_supported")


def decision(result, ms):
    if result["verification_status"] == "error" or result.get("verification_error"):
        raise RuntimeError("Verifier failed")
    abstained = result["abstained"]
    answer = None if abstained else result["answer"]
    sources = [chunk.id for chunk, _ in result["results"]]
    citations = [] if abstained else result["citations"]
    if not abstained and (
        result["verification_status"] != "supported"
        or not citations
        or CitationExtractor().extract(answer) != citations
        or any(type(i) is not int or not 1 <= i <= len(sources) for i in citations)
    ):
        raise ValueError("Invalid pipeline result")
    return {
        "abstained": abstained,
        "reason": result["abstention_reason"],
        "answer": answer,
        "citations": citations,
        "sources": sources,
        "verification": result["verification_status"],
        "ms": ms,
    }


def load_run(path, questions, env=None):
    run = read(path)
    rows = run["rows"]
    if (run["environment"]["manifest"] != MANIFEST
            or (env is not None and run["environment"] != env)
            or list(rows) != [q.id for q in questions[:len(rows)]]
            or digest(rows) != run["rows_sha256"]):
        raise ValueError("Incompatible or damaged checkpoint. Preserve it before restarting.")
    return run


def collect(pipeline, questions, run, path):
    rows = run["rows"]
    for q in questions[len(rows):]:
        print(f"[{len(rows) + 1}/{len(questions)}] {q.id}", flush=True)
        try:
            start = perf_counter()
            result = pipeline.ask(q.question)
            ms = round((perf_counter() - start) * 1000, 3)
            row = decision(result, ms)
        except Exception as exc:
            # No exception text, prompts or provider bodies in logs or saved results.
            raise RuntimeError(
                f"{q.id} pending ({type(exc).__name__}). Retry with --run."
            ) from None
        rows[q.id] = row
        run["rows_sha256"] = digest(rows)
        write(path, run)


def live(manifest, passages, questions, output):
    path = output / "run.json"
    review = output / "review.json"
    if review.exists() and not path.exists():
        raise ValueError("Review exists without a checkpoint. Preserve it before restarting.")
    env = environment(manifest)
    run = load_run(path, questions, env) if path.exists() else {"environment": env, "rows": {}}
    if len(run["rows"]) < len(questions):
        from app.generation.nemotron_llm import NemotronLLM

        with closing(NemotronLLM(**manifest["generation"])) as llm:
            with search_index(manifest, passages) as retriever:
                pipeline = RAGPipeline(
                    retriever=retriever, llm=llm,
                    evidence_verifier=EvidenceVerifier(llm) if manifest["verify_evidence"] else None,
                    **manifest["pipeline"],
                )
                collect(pipeline, questions, run, path)

    if not review.exists():
        write(review, make_review(passages, questions, run))
    return summarize(questions, run, review, passages)


def make_review(passages, questions, run):
    texts = {p.id: p.text for p in passages}
    entries = {}
    for q in questions:
        row = run["rows"][q.id]
        if row["abstained"]:
            continue
        entries[q.id] = {
            "question": q.question,
            "reference": q.reference,
            "expected_abstention_reason": q.reason,
            "reference_evidence": q.evidence,
            "answer": row["answer"],
            "context": {
                f"S{i}": {"id": key, "text": texts[key], "cited": i in row["citations"]}
                for i, key in enumerate(row["sources"], 1)
            },
            "grades": dict.fromkeys(GRADES),
        }
    return {"run_sha256": digest(run), "answers": entries}


def review_counts(actual, expected):
    if (actual["run_sha256"] != expected["run_sha256"]
            or actual["answers"].keys() != expected["answers"].keys()):
        raise ValueError("Review does not match this run")
    totals = {name: {"passed": 0, "graded": 0} for name in GRADES}
    for key, entry in actual["answers"].items():
        original = expected["answers"][key]
        grades = entry["grades"]
        if (not isinstance(grades, dict) or set(grades) != set(GRADES)
                or digest({**entry, "grades": original["grades"]}) != digest(original)):
            raise ValueError(f"Only edit grades for {key}")
        for name, value in grades.items():
            if value is not None:
                if type(value) is not bool:
                    raise ValueError(f"Use true, false or null for {key} / {name}")
                totals[name]["graded"] += 1
                totals[name]["passed"] += int(value)
    return totals


def summarize(questions, run, review, passages):
    rows = run["rows"]
    if len(rows) != len(questions):
        raise ValueError(f"Incomplete run ({len(rows)}/{len(questions)}). Resume with --run.")
    expected = sum(q.should_abstain for q in questions)
    false = sum(not q.should_abstain and rows[q.id]["abstained"] for q in questions)
    missed = sum(q.should_abstain and not rows[q.id]["abstained"] for q in questions)
    correct = len(rows) - false - missed
    return {
        "questions": len(rows),
        "answerable": len(rows) - expected,
        "expected_abstentions": expected,
        "correct_abstentions": expected - missed,
        "missed_abstentions": missed,
        "false_abstentions": false,
        "decision_agreement": correct / len(rows),
        "abstention_reasons": Counter(r["reason"] for r in rows.values() if r["abstained"]),
        "pipeline": latency(rows.values()),
        "answers_to_review": sum(not r["abstained"] for r in rows.values()),
        "human_review": review_counts(read(review), make_review(passages, questions, run)),
    }
