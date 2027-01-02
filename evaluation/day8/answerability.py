"""Replay evidence sufficiency on released Orlo answers. Offline by default."""

import argparse
from contextlib import closing
import json
from time import perf_counter

from . import replay
from .fixture import OUTPUT, digest, load, read, source_digest
from .generation import load_run
from .retrieval import latency
from .storage import write


DESTINATION = OUTPUT.parent / "orlo_answerability_v1" / "judgments.json"
TOKENS = ("ENOUGH", "UNKNOWN")
TASK = """Does the passage settle the exact question?
Use only the passage and facts or assumptions given in the question.
If different answers remain possible, return UNKNOWN.
Otherwise return ENOUGH. Output one word only."""


def prepare(run, manifest, passages, questions):
    # Reuse the verifier replay's validation of the baseline and released citations.
    eligible = replay.prepare(run, manifest, passages, questions)
    texts = {p.id: p.text for p in passages}
    prompts = {}
    for key, item in eligible.items():
        row = run["rows"][key]
        # CitationExtractor returns sorted, distinct, one-based source numbers.
        passage = "\n\n".join(texts[row["sources"][i - 1]] for i in row["citations"])
        prompts[key] = f"{TASK}\nQuestion: {item['question']}\nPassage: {passage}"
    return prompts


def resume(path, run, prompts, settings):
    if not path.exists():
        return digest([run, prompts, settings, {}]), {}, {}
    saved = read(path)
    if not isinstance(saved, dict):
        raise ValueError("Invalid answerability checkpoint.")
    pilot = saved["pilot"]
    # Earlier v1 runs kept single-passage pilot verdicts separately, without
    # timings. Reconstruct their original binding. Fresh runs start empty.
    if not isinstance(pilot, dict) or not pilot.keys() <= prompts.keys():
        raise ValueError("Unexpected pilot keys.")
    bound_pilot = {}
    for key, token in pilot.items():
        row = run["rows"][key]
        if len(row["citations"]) != 1 or token not in TOKENS:
            raise ValueError("Invalid pilot decision.")
        bound_pilot[key] = (row["sources"][row["citations"][0] - 1], token)

    binding = digest([run, prompts, settings, bound_pilot])
    rows = saved["rows"]
    order = [k for k in prompts if k not in pilot]
    if (saved["binding"] != binding or not isinstance(rows, dict)
            or list(rows) != order[:len(rows)] or saved["rows_digest"] != digest(rows)):
        raise ValueError("Answerability checkpoint mismatch. Preserve the original files.")
    for row in rows.values():
        if (not isinstance(row, dict) or set(row) != {"token", "ms"}
                or row["token"] not in TOKENS):
            raise ValueError("Invalid saved judgment.")
    if rows:
        latency(rows.values())  # Also validates partial timings before a paid resume.
    return binding, pilot, rows


def collect(llm, pending, rows, binding, pilot, path):
    for i, (key, prompt) in enumerate(pending.items(), 1):
        print(f"[{i}/{len(pending)}] {key}", flush=True)
        try:
            start = perf_counter()
            token = llm.generate(prompt).strip().upper()
            elapsed = round((perf_counter() - start) * 1000, 3)
        except Exception as exc:
            raise RuntimeError(
                f"{key} pending ({type(exc).__name__}). Retry with --run."
            ) from None
        if token not in TOKENS:
            raise RuntimeError(f"{key} pending (invalid verdict). Retry with --run.")
        rows[key] = {"token": token, "ms": elapsed}
        write(path, {"binding": binding, "pilot": pilot, "rows": rows,
                     "rows_digest": digest(rows)})


def compare(questions, prompts, pilot, rows):
    decisions = {**pilot, **{k: row["token"] for k, row in rows.items()}}
    if decisions.keys() != prompts.keys():
        raise ValueError("Incomplete answerability replay. Use --run to resume.")
    kept = {k for k, token in decisions.items() if token == "ENOUGH"}

    def paired(subset):
        ids = {q.id for q in subset}
        original = replay.decisions(subset, ids & prompts.keys())
        after = replay.decisions(subset, ids & kept)
        gains = original["missed_abstentions"] - after["missed_abstentions"]
        losses = after["false_abstentions"] - original["false_abstentions"]
        return {
            "original": original,
            "with_answerability": after,
            "misses_prevented": gains,
            "new_false_abstentions": losses,
            "decision_change_pp": round(100 * (gains - losses) / len(subset), 2),
        }

    report = {"full_benchmark": paired(questions), "timed_judgments": len(rows),
              "extra_judge_timing": latency(rows.values()) if rows else None}
    if pilot:
        report["pilot"] = paired([q for q in questions if q.id in pilot])
        if rows:
            report["remaining_judgments"] = paired([q for q in questions if q.id in rows])
    return report


def main(argv=None, *, original=OUTPUT, path=DESTINATION):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Send pending questions and cited text to NVIDIA")
    modes.add_argument("--report", action="store_true", help="Score a complete checkpoint offline")
    args = parser.parse_args(argv)
    manifest, passages, questions = load()
    run = load_run(original / "run.json", questions)
    prompts = prepare(run, manifest, passages, questions)
    settings = manifest["generation"]
    binding, pilot, rows = resume(path, run, prompts, settings)
    pending = {k: p for k, p in prompts.items() if k not in pilot and k not in rows}
    if not (args.run or args.report):
        print(json.dumps({
            "eligible": len(prompts), "pending": len(pending),
            "unchanged_abstentions": len(questions) - len(prompts),
            "pilot": len(pilot), "timed_judgments": len(rows),
        }, indent=2))
        print("Offline validation only. No model calls or writes.")
        return

    if args.run and pending:
        if source_digest() != manifest["pipeline_sha256"]:
            raise ValueError("Application sources differ from the frozen experiment.")
        from app.generation.nemotron_llm import NemotronLLM

        with closing(NemotronLLM(**settings)) as llm:
            collect(llm, pending, rows, binding, pilot, path)
    print(json.dumps(compare(questions, prompts, pilot, rows), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    except (KeyError, TypeError, AttributeError) as exc:
        raise SystemExit("Check the original run and answerability checkpoint.") from None
