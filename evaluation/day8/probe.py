"""Compare the original and example-free verdict instructions on two controls."""

import argparse
from contextlib import closing
import json
from types import SimpleNamespace

from . import second_pass
from .fixture import HERE, MANIFEST, digest, read


QUESTION = "Where did the Oakfield concert take place on Tuesday?"
ANSWER = "The Oakfield concert took place at Pine Hall on Tuesday. [S1]"
SOURCES = {
    "confirmed": "The Oakfield concert took place at Pine Hall on Tuesday.",
    "conditional": "The Oakfield concert will move to Pine Hall on Tuesday if it rains.",
}

# Keep the original judge and its checkpoint fingerprint intact.
EXAMPLE = """Each groups value must have the form
{"supported":false,"quotes":{"[S1]":null}} with the actual markers."""
SCHEMA = """Each group value must be an object with exactly two keys.
"supported" is a JSON boolean. "quotes" maps each actual source marker
in that group to a verbatim excerpt string or null."""


def cases():
    if second_pass.RUBRIC.count(EXAMPLE) != 1:
        raise RuntimeError("The original verdict instructions changed. Review this probe.")
    variants = {
        "original": second_pass.RUBRIC,
        "schema_only": second_pass.RUBRIC.replace(EXAMPLE, SCHEMA),
    }
    # Reverse the order for the second case. Only the format instructions vary
    # within each pair. No saved questions, decisions or grades enter this path.
    for name, passage in SOURCES.items():
        payload = second_pass.inputs(QUESTION, ANSWER, [SimpleNamespace(text=passage)])
        order = variants if name == "confirmed" else reversed(variants)
        for variant in order:
            yield name, variant, variants[variant], payload


class Capture:
    """Change only the rubric prefix and keep the text passed to the real parser."""

    def __init__(self, llm, rubric):
        self.llm = llm
        self.rubric = rubric
        self.response = None

    def generate(self, prompt):
        if not prompt.startswith(second_pass.RUBRIC):
            raise RuntimeError("Unexpected judge prompt")
        suffix = prompt[len(second_pass.RUBRIC):]
        self.response = self.llm.generate(self.rubric + suffix)
        return self.response


def inspect_verdict(llm, rubric, payload):
    capture = Capture(llm, rubric)
    try:
        final = second_pass.judge(capture, payload)
    except ValueError:
        if capture.response is None:
            raise
        # An invalid response is a technical failure, never a successful refusal.
        return {"raw": capture.response, "error": "invalid_verdict", "accepted": None}

    parsed = json.loads(capture.response)
    before = {key: parsed[key] for key in second_pass.CHECKS if key != "citations_correct"}
    before["citations_correct"] = all(g["supported"] for g in parsed["groups"].values())
    return {
        "raw": capture.response,
        "local_vetoes": [key for key in final if before[key] and not final[key]],
        "failed": [key for key, passed in final.items() if not passed],
        "accepted": all(final.values()),
    }


def run(llm):
    for name, variant, rubric, payload in cases():
        verdict = inspect_verdict(llm, rubric, payload)
        print(json.dumps({
            "case": name, "prompt": variant, "expected_accept": name == "confirmed",
            **verdict,
        }), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="Make four NVIDIA judge calls on invented examples")
    args = parser.parse_args(argv)
    manifest = read(HERE / "manifest.json")
    if digest(manifest) != MANIFEST:
        raise SystemExit("Orlo manifest changed.")
    if not args.run:
        for name, variant, _, _ in cases():
            print(name, variant, "expected", "accept" if name == "confirmed" else "reject")
        print("Plan only. No model calls. Use --run for four live judgments.")
        return

    from app.generation.nemotron_llm import NemotronLLM

    try:
        with closing(NemotronLLM(**manifest["generation"])) as llm:
            run(llm)
    except Exception as exc:
        # Keep provider error bodies and credentials out of the diagnostic.
        raise SystemExit(f"Probe stopped ({type(exc).__name__}). Check NVIDIA access. "
                         "A new --run starts all four calls again.") from None


if __name__ == "__main__":
    main()
