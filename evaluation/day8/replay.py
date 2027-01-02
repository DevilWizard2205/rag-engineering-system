"""Replay an extra verifier on the original Day 8 answers. Offline by default."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

from app.generation.citations import CitationExtractor
from . import second_pass
from .fixture import OUTPUT, digest, load, read, source_digest
from .generation import GRADES, load_run, make_review, review_counts
from .retrieval import latency
from .storage import write


DESTINATION = OUTPUT.parent / "orlo_verifier_v1" / "replay.json"


def prepare(run, manifest, passages, questions):
    rows = run["rows"]
    if list(rows) != [q.id for q in questions]:
        raise ValueError("Complete the original Day 8 run before replaying it.")
    if run["environment"]["pipeline"] != manifest["pipeline_sha256"]:
        raise ValueError("Unexpected baseline pipeline.")
    latency(rows.values())
    lookup = {p.id: p for p in passages}
    payloads = {}
    for q in questions:
        row = rows[q.id]
        ids = row["sources"]
        if (type(row["abstained"]) is not bool or not isinstance(ids, list)
                or len(ids) != manifest["pipeline"]["final_top_k"]
                or len(set(ids)) != len(ids) or not set(ids) <= lookup.keys()):
            raise ValueError(f"Malformed decision or sources at {q.id}")
        if row["abstained"]:
            if (row["verification"] not in {"not_run", "insufficient"}
                    or row["answer"] is not None or row["citations"] != []
                    or not row["reason"] or row["reason"] in {"repair_error", "verification_error"}):
                raise ValueError(f"Invalid abstention at {q.id}")
            continue

        answer, markers = row["answer"], row["citations"]
        if (row["verification"] != "supported" or row["reason"] is not None
                or not isinstance(answer, str) or not isinstance(markers, list) or not markers
                or any(type(n) is not int or not 1 <= n <= len(ids) for n in markers)
                or CitationExtractor().extract(answer) != markers):
            raise ValueError(f"Invalid released answer at {q.id}")
        payloads[q.id] = second_pass.inputs(q.question, answer, [lookup[k] for k in ids])
    return payloads


def identity(run, manifest):
    return {
        "run_sha256": digest(run),
        "judge_sha256": digest(Path(second_pass.__file__).read_text(encoding="utf-8")),
        "model": manifest["generation"],
    }


def resume(path, binding, eligible):
    if not path.exists():
        return {}
    saved = read(path)
    rows = saved["rows"]
    if (saved["binding"] != binding or saved["rows_sha256"] != digest(rows)
            or list(rows) != list(eligible)[:len(rows)]):
        raise ValueError("Replay checkpoint mismatch. Keep the original run and replay together.")
    for key, row in rows.items():
        checks = row["checks"]
        if (set(checks) != set(second_pass.CHECKS)
                or any(type(v) is not bool for v in checks.values())):
            raise ValueError(f"Invalid replay checks at {key}")
    if rows:
        latency(rows.values())  # Validate timings even for a partially completed replay.
    return rows


def collect(llm, payloads, rows, binding, path):
    for key, payload in payloads.items():
        if key in rows:
            continue
        print(f"[{len(rows)+1}/{len(payloads)}] {key}", flush=True)
        try:
            start = perf_counter()
            checks = second_pass.judge(llm, payload)
            elapsed = round(1000 * (perf_counter() - start), 3)
        except Exception as exc:
            # Provider messages can contain request data. Never persist them.
            raise RuntimeError(
                f"{key} pending ({type(exc).__name__}). Retry with --run."
            ) from None
        rows[key] = {"checks": checks, "ms": elapsed}
        write(path, {"binding": binding, "rows": rows, "rows_sha256": digest(rows)})


def decisions(questions, released):
    expected = {q.id for q in questions if q.should_abstain}
    false = sum(not q.should_abstain and q.id not in released for q in questions)
    missed = len(expected & released)
    matched = len(questions) - false - missed
    return {
        "answers": len(released),
        "correct_abstentions": len(expected - released),
        "missed_abstentions": missed,
        "false_abstentions": false,
        "agreement": f"{matched}/{len(questions)}",
    }


def diagnostics(questions, run):
    rows = run["rows"]
    missed = Counter(q.category for q in questions if q.should_abstain
                     and not rows[q.id]["abstained"])
    false = [q for q in questions if not q.should_abstain and rows[q.id]["abstained"]]
    return {
        "missed_by_category": dict(missed),
        "false_abstentions_with_all_references": [
            q.id for q in false if set(q.evidence) <= set(rows[q.id]["sources"])
        ],
        "answers_missing_reference_passages": [
            q.id for q in questions if not q.should_abstain and not rows[q.id]["abstained"]
            and not set(q.evidence) <= set(rows[q.id]["sources"])
        ],
    }


def compare(questions, eligible, rows, review=None):
    if set(rows) != set(eligible):
        raise ValueError("Incomplete replay. Use --run to resume.")
    withheld = {
        key: [k for k in second_pass.CHECKS if not row["checks"][k]]
        for key, row in rows.items() if not all(row["checks"].values())
    }
    retained = set(eligible) - withheld.keys()
    recovered = [q.id for q in questions if q.should_abstain and q.id in withheld]
    lost = [q.id for q in questions if not q.should_abstain and q.id in withheld]
    result = {
        "original": decisions(questions, set(eligible)),
        "with_second_pass": decisions(questions, retained),
        "missed_abstentions_prevented": recovered,
        "new_false_abstentions": lost,
        "decision_change_pp": round(100 * (len(recovered) - len(lost)) / len(questions), 2),
        "withheld_by_check": withheld,
        "completed_judgments": len(rows),
        "extra_judge_timing": latency(rows.values()) if rows else None,
    }
    if review is not None:
        # Grades are read locally only after the original comparisons are complete.
        for name, subset in (("withheld", withheld), ("retained", retained)):
            grades = [review["answers"][key]["grades"] for key in subset]
            result[name + "_review"] = {
                field: {"passed": sum(g[field] is True for g in grades),
                        "graded": sum(g[field] is not None for g in grades)}
                for field in GRADES
            }
    return result


def main(argv=None, *, original=OUTPUT, path=DESTINATION):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Send pending answers to NVIDIA")
    modes.add_argument("--report", action="store_true", help="Compare finished decisions offline")
    args = parser.parse_args(argv)
    manifest, passages, questions = load()
    run = load_run(original / "run.json", questions)
    payloads = prepare(run, manifest, passages, questions)
    binding = identity(run, manifest)
    rows = resume(path, binding, payloads)
    pending = len(payloads) - len(rows)
    if not (args.run or args.report):
        print(json.dumps({
            "original": decisions(questions, set(payloads)),
            "diagnostics": diagnostics(questions, run),
            "eligible": len(payloads), "pending": pending,
            "unchanged_abstentions": len(questions) - len(payloads),
        }, indent=2))
        print("Offline validation only. No model calls or writes.")
        return

    if args.run and pending:
        if source_digest() != manifest["pipeline_sha256"]:
            raise ValueError("Application sources differ from the frozen experiment.")
        from app.generation.nemotron_llm import NemotronLLM

        with closing(NemotronLLM(**manifest["generation"])) as llm:
            collect(llm, payloads, rows, binding, path)

    review = None
    if args.report and (original / "review.json").exists():
        review = read(original / "review.json")
        review_counts(review, make_review(passages, questions, run))
    print(json.dumps(compare(questions, payloads, rows, review), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    except (KeyError, TypeError, AttributeError) as exc:
        raise SystemExit("Check the original run, replay and review formats.") from None
