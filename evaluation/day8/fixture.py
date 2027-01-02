"""Validate the frozen inputs without initializing the index or either model."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE.parent / "results" / "orlo_v1"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MIX = {"single": 15, "multi": 10, "challenge": 5, "missing": 10, "underspecified": 10}
MANIFEST = "aef09db7b30d333c1562f7ad323df8497f89280de7240a9c2cea7efe6b4ba3f0"


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Text
    text: Text


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Text
    category: Literal["single", "multi", "challenge", "missing", "underspecified"]
    question: Text
    reference: Text | None
    evidence: dict[Text, Text]
    reason: Text | None

    @property
    def should_abstain(self):
        return self.category in {"missing", "underspecified"}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path.name}")
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def source_digest():
    """Capture the pipeline and model adapters even in a checkout without Git."""
    files = [ROOT / "app/ingestion/chunking/chunk.py"]
    for part in ("retrieval", "indexing", "generation"):
        files.extend((ROOT / "app" / part).rglob("*.py"))
    return digest({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
                   for p in files})


def validate(passages, questions):
    corpus = {p.id: p.text for p in passages}
    if len(corpus) != 40 or len(passages) != 40 or len(set(corpus.values())) != 40:
        raise ValueError("Expected 40 distinct passages")
    if Counter(q.category for q in questions) != MIX:
        raise ValueError("Unexpected question mix")
    if len({" ".join(q.question.casefold().split()) for q in questions}) != 50:
        raise ValueError("Duplicate question")
    for i, q in enumerate(questions, 1):
        if q.id != f"o{i:03}":
            raise ValueError("Invalid question ID or order")
        if q.should_abstain:
            if q.evidence or q.reference is not None or not q.reason:
                raise ValueError(f"{q.id} needs an abstention reason only")
            continue
        counts = {2, 3} if q.category == "multi" else {1}
        if not q.reference or q.reason is not None or len(q.evidence) not in counts:
            raise ValueError(f"{q.id} has incomplete labels")
        for source, quote in q.evidence.items():
            if source not in corpus or quote not in corpus[source]:
                raise ValueError(f"{q.id} has invalid evidence for {source}")


def load(folder=HERE):
    manifest = read(folder / "manifest.json")
    if digest(manifest) != MANIFEST:
        raise ValueError("Orlo v1 manifest changed")
    corpus = read(folder / "corpus.json")
    cases = read(folder / "questions.json")
    if digest([corpus, cases]) != manifest["data_sha256"]:
        raise ValueError("Orlo v1 corpus or questions changed")
    passages = TypeAdapter(list[Passage]).validate_python(corpus)
    questions = TypeAdapter(list[Question]).validate_python(cases)
    validate(passages, questions)
    return manifest, passages, questions
