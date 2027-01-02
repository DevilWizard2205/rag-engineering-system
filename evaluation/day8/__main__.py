"""Run from the project root with python -m evaluation.day8."""

import argparse
import json

from . import retrieval
from .fixture import HERE, OUTPUT, load, read
from .storage import write


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="Rescore the saved CPU rankings offline")
    mode.add_argument("--retrieval", action="store_true", help="Run local search. May download models.")
    mode.add_argument("--run", action="store_true", help="Run or resume generation using NVIDIA")
    mode.add_argument("--report", action="store_true", help="Score saved decisions and manual grades")
    args = parser.parse_args(argv)
    manifest, passages, questions = load()
    if args.baseline:
        results = retrieval.report(read(HERE / "baseline.json"), passages, questions, manifest)
    elif args.retrieval:
        run = {"environment": retrieval.environment(manifest)}
        with retrieval.search_index(manifest, passages) as index:
            import torch

            run["environment"].update(
                device=str(index.embedding_model.model.device), threads=torch.get_num_threads()
            )
            run["rows"] = retrieval.measure(index, questions, manifest["pipeline"])
        results = retrieval.report(run, passages, questions, manifest)
        write(OUTPUT / "retrieval.json", run)
        print("Rankings saved to", OUTPUT / "retrieval.json")
    elif args.run or args.report:
        from . import generation

        if args.run:
            results = generation.live(manifest, passages, questions, OUTPUT)
        else:
            run = generation.load_run(OUTPUT / "run.json", questions)
            results = generation.summarize(questions, run, OUTPUT / "review.json", passages)
        print("Review file", OUTPUT / "review.json")
    else:
        expected = sum(q.should_abstain for q in questions)
        print(f"Orlo v1 | {len(passages)} passages | {len(questions)} questions | "
              f"{len(questions) - expected} answerable | {expected} expected abstentions")
        print("Data SHA-256", manifest["data_sha256"])
        print("Validation only. No model or network calls.")
        return
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
