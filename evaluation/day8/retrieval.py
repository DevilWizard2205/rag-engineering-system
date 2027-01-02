"""Observe the production search path without reimplementing ranking."""

from contextlib import contextmanager
from importlib.metadata import version
import math
import platform
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from .fixture import MANIFEST, source_digest


METHODS = ("bm25", "dense", "rrf", "reranked")
MODEL_FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
]


def environment(manifest):
    actual = source_digest()
    if actual != manifest["pipeline_sha256"]:
        raise ValueError("Pipeline differs from the frozen baseline. Use the benchmark commit.")
    packages = ("rank-bm25", "chromadb", "torch", "transformers", "sentence-transformers",
                "huggingface-hub", "openai")
    return {
        "manifest": MANIFEST,
        "pipeline": actual,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in packages},
    }


@contextmanager
def search_index(manifest, passages):
    from huggingface_hub import constants, snapshot_download

    from app.indexing.indexer import Indexer
    from app.ingestion.chunking.chunk import Chunk
    from app.retrieval.embeddings import EmbeddingModel
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.vector_store import ChromaVectorStore

    chunks = [Chunk(id=p.id, text=p.text, metadata={"corpus": "orlo_v1"}) for p in passages]
    paths = {
        key: snapshot_download(**spec, allow_patterns=MODEL_FILES,
                               local_files_only=constants.HF_HUB_OFFLINE)
        for key, spec in manifest["models"].items()
    }
    embedder = EmbeddingModel(model_name=paths["embedding"])
    with TemporaryDirectory(prefix="orlo-") as folder:
        store = ChromaVectorStore(collection_name="orlo_v1", persist_directory=folder)
        try:
            Indexer(embedder, store).index_chunks(chunks)
            if store.collection.count() != len(chunks):
                raise ValueError("Incomplete temporary index")
            yield HybridRetriever(store, embedder, chunks=chunks, rrf_k=manifest["rrf_k"],
                                  reranker_model=paths["reranker"])
        finally:
            store.close()


class RankingRecorder:
    """Capture the two RRF inputs and its output on this private retriever."""

    def __init__(self, fusion):
        self.fusion = fusion
        self.ranks = {}

    def fuse(self, ranked_lists, top_k):
        bm25, dense = ranked_lists
        fused = self.fusion.fuse(ranked_lists=ranked_lists, top_k=top_k)
        self.ranks = {"bm25": list(bm25), "dense": list(dense),
                      "rrf": [key for key, _ in fused]}
        return fused


def measure(retriever, questions, config):
    k = config["final_top_k"]
    recorder = RankingRecorder(retriever.rrf)
    rows = []
    retriever.rrf = recorder
    try:
        for q in questions:
            if q.should_abstain:
                continue
            recorder.ranks = {}
            start = perf_counter()
            result = retriever.search(query=q.question,
                                      retrieval_top_k=config["retrieval_top_k"],
                                      final_top_k=k)
            ms = round((perf_counter() - start) * 1000, 3)
            rows.append({"id": q.id, "ms": ms,
                         **{key: ids[:k] for key, ids in recorder.ranks.items()},
                         "reranked": [chunk.id for chunk, _ in result]})
    finally:
        retriever.rrf = recorder.fusion
    return rows


def latency(rows):
    times = sorted(row["ms"] for row in rows)
    if not times or not all(type(t) in (int, float) and math.isfinite(t) and t >= 0
                            for t in times):
        raise ValueError("Expected nonnegative timings")
    return {f"p{p}_ms": times[math.ceil(len(times) * p / 100) - 1] for p in (50, 95)}


def scores(pairs):
    """Each question has one vote. Missing references contribute zero."""
    result = {}
    for k in (1, 3, 5):
        counts = [len(gold.intersection(rank[:k])) for gold, rank in pairs]
        result[f"hit@{k}"] = mean(n > 0 for n in counts)
        result[f"recall@{k}"] = mean(n / len(gold) for n, (gold, _) in zip(counts, pairs))
        result[f"all@{k}"] = mean(n == len(gold) for n, (gold, _) in zip(counts, pairs))
    result["mrr@5"] = mean(
        next((1 / i for i, key in enumerate(rank[:5], 1) if key in gold), 0)
        for gold, rank in pairs
    )
    multi = [(gold, rank) for gold, rank in pairs if len(gold) > 1]
    result["multi_all@5"] = mean(gold.issubset(rank[:5]) for gold, rank in multi) if multi else None
    return result


def report(run, passages, questions, manifest):
    gold = {q.id: set(q.evidence) for q in questions if not q.should_abstain}
    rows = run["rows"]
    if (run["environment"]["manifest"] != MANIFEST
            or run["environment"]["pipeline"] != manifest["pipeline_sha256"]
            or [r["id"] for r in rows] != list(gold)):
        raise ValueError("Wrong benchmark or incomplete retrieval run")
    keys = {p.id for p in passages}
    totals = {}
    for method in METHODS:
        pairs = []
        for row in rows:
            rank = row[method]
            if not isinstance(rank, list) or len(rank) != 5 or len(set(rank) & keys) != 5:
                raise ValueError(f"Invalid ranking for {row['id']} / {method}")
            pairs.append((gold[row["id"]], rank))
        totals[method] = {k: round(v, 4) if v is not None else None
                          for k, v in scores(pairs).items()}
    return {"answerable": len(gold), "metrics": totals, "full_search": latency(rows)}
