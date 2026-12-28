"""Validate by default. Only --run makes inference requests. See HOLDOUT.md."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

BASE = Path(__file__).resolve().parent
QUESTIONS = BASE / "holdout_v1.json"
OUTPUT = BASE / "results" / "holdout_v1"
COUNTS = {"paraphrase": 12, "multi_document": 10, "misleading_premise": 8,
          "unsupported_claim": 6, "ambiguous": 6, "unanswerable": 8}
NEGATIVE = {"unsupported_claim", "ambiguous", "unanswerable"}


def clean(text):
    return " ".join(re.sub(r"<[^>]*>", " ", text).split())


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate(rows, old, chunks):
    if len(chunks) != 55:
        raise ValueError(f"Expected 55 seed chunks, found {len(chunks)}. Check the collection.")
    if Counter(q["category"] for q in rows) != COUNTS:
        raise ValueError("Unexpected category counts")
    if {q["id"] for q in rows} != {f"h{i:03}" for i in range(1, 51)}:
        raise ValueError("Unexpected or duplicate IDs")
    seen = {normalized(q["question"]) for q in old}
    for q in rows:
        key = normalized(q["question"])
        if not key or key in seen:
            raise ValueError(f"Empty or duplicate question {q['id']}")
        seen.add(key)
        abstain = q["category"] in NEGATIVE
        if q["should_abstain"] is not abstain:
            raise ValueError(f"Incorrect abstention label for {q['id']}")
        refs = q["expected_sources"]
        evidence = q.get("evidence", {})
        if refs != list(evidence):
            raise ValueError(f"Misaligned reference list for {q['id']}")
        if abstain:
            if refs or q["expected_answer"] is not None or not q.get("missing_information"):
                raise ValueError(f"Invalid abstention fixture {q['id']}")
            continue
        if not q["expected_answer"] or not refs:
            raise ValueError(f"Missing answer or evidence for {q['id']}")
        if q["category"] == "multi_document" and len({r.rsplit("_chunk_", 1)[0] for r in refs}) < 2:
            raise ValueError(f"Expected distinct documents for {q['id']}")
        for ref, expected in evidence.items():
            if ref not in chunks or clean(chunks[ref]) != expected:
                raise ValueError(f"{q['id']}: content mismatch in {ref}. Inspect the index before running.")


def summary(rows, saved):
    usable = [(q, saved[q["id"]]) for q in rows
              if q["id"] in saved and not saved[q["id"]].get("error")]
    print(f"Completed: {len(usable)}/{len(rows)} | Errors: {len(saved)-len(usable)}")
    if not usable:
        return
    answerable = [(q, r) for q, r in usable if not q["should_abstain"]]
    abstain = [r for q, r in usable if q["should_abstain"]]
    print("Correct abstentions:", sum(r["abstained"] for r in abstain), "/", len(abstain))
    print("False abstentions:", sum(r["abstained"] for _, r in answerable), "/", len(answerable))
    print("Decision agreement:", sum(q["should_abstain"] == r["abstained"] for q, r in usable),
          "/", len(usable))
    for k in (1, 3, 5):
        pairs = [(set(q["expected_sources"]), set(r["retrieved_sources"][:k]))
                 for q, r in answerable]
        if pairs:
            print(f"Top {k}: any reference {sum(bool(a & b) for a,b in pairs)}/{len(pairs)}, "
                  f"all references {sum(a <= b for a,b in pairs)}/{len(pairs)}")
    print("Answer correctness and citation support require separate review.")


def build_pipeline(store):
    from app.generation.evidence_verifier import EvidenceVerifier
    from app.generation.nemotron_llm import NemotronLLM
    from app.generation.pipeline import RAGPipeline
    from app.retrieval.embeddings import EmbeddingModel
    from app.retrieval.hybrid import HybridRetriever

    llm = NemotronLLM()
    retriever = HybridRetriever(vector_store=store, embedding_model=EmbeddingModel())
    return RAGPipeline(retriever, llm, retrieval_top_k=10, final_top_k=5,
                       evidence_verifier=EvidenceVerifier(llm))


def evaluate(pipeline, question):
    start = time.perf_counter()
    result = pipeline.ask(question)
    fields = ("answer", "raw_answer", "citations", "citation_validation", "confidence",
              "retrieval_confidence", "verification_checks", "verification_status",
              "verification_error", "abstained", "abstention_reason")
    row = {name: result[name] for name in fields}
    row["latency_seconds"] = round(time.perf_counter() - start, 3)
    row["retrieved_sources"] = [chunk.id for chunk, _ in result["results"]]
    if row["verification_status"] == "error":
        row["error"] = row["verification_error"] or "verification_error"
    return row


def save(path, state):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run(rows, chunks, store, output, factory=build_pipeline):
    signature = fingerprint({"questions": rows, "chunks": chunks,
                             "top_k": [10, 5], "verification": True})
    state = {"signature": signature, "results": {}}
    if output.exists():
        state = json.loads(output.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("Different benchmark or corpus. Preserve the existing run separately.")
    saved = state["results"]
    pipeline = None
    for i, q in enumerate(rows, 1):
        key = q["id"]
        if key in saved and not saved[key].get("error"):
            continue
        if pipeline is None:
            pipeline = factory(store)
        print(f"[{i}/{len(rows)}] {key}", flush=True)
        try:
            # The model receives only the question. Do not send labels or references.
            row = evaluate(pipeline, q["question"])
        except Exception as exc:
            row = {"error": type(exc).__name__}
        saved[key] = row
        save(output, state)
        if row.get("error"):
            print(f"Stopped at {key}: {row['error']}. Rerun --run to retry.")
            summary(rows, saved)
            return 1
    summary(rows, saved)
    print("Results:", output)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run or resume live Nemotron evaluation")
    args = parser.parse_args()
    rows = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    old = json.loads((BASE / "golden_questions.json").read_text(encoding="utf-8"))
    db = BASE.parent / "data" / "chroma"
    if not db.is_dir():
        raise SystemExit(f"Missing local index at {db}")
    import chromadb
    client = chromadb.PersistentClient(path=str(db))
    data = client.get_collection("rag_chunks").get(include=["documents"])
    chunks = dict(zip(data["ids"], data["documents"], strict=True))
    validate(rows, old, chunks)
    print("Validated 50 questions | 30 answerable | 20 expected abstentions | 55 indexed chunks")
    print("Dataset fingerprint:", fingerprint(rows))
    if not args.run:
        print("Validation only. No generation or embedding calls made.")
        return 0
    from app.retrieval.vector_store import ChromaVectorStore
    store = ChromaVectorStore(persist_directory=str(db))
    return run(rows, chunks, store, OUTPUT / "run.json")


if __name__ == "__main__":
    raise SystemExit(main())
