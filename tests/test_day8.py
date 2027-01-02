"""Offline checks for Orlo v1. Never download weights or call a provider."""

from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.day8 import fixture, generation, retrieval
from evaluation.day8.__main__ import main
from evaluation.day8.fixture import HERE, MANIFEST, load, read
from evaluation.day8.storage import write


@pytest.fixture
def data():
    return load()


def test_validate_and_rescore_are_offline(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Started inference")

    monkeypatch.setattr(retrieval, "search_index", forbidden)
    monkeypatch.setattr(generation, "live", forbidden)
    main([])
    assert "30 answerable | 20 expected abstentions" in capsys.readouterr().out
    main(["--baseline"])
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["reranked"]["multi_all@5"] == 0.8
    assert report["metrics"]["dense"]["recall@5"] == 0.9722


def test_no_reused_questions_or_reference_ids(data):
    _, passages, questions = data
    old = [row for name in ("holdout_v1", "golden_questions")
           for row in read(HERE.parent / f"{name}.json")]
    assert {q.question.casefold() for q in questions}.isdisjoint(
        row["question"].casefold() for row in old
    )
    assert {p.id for p in passages}.isdisjoint(
        key for row in old for key in row["expected_sources"]
    )


def test_freeze_survives_windows_line_endings_and_rejects_edits(tmp_path):
    for name in ("corpus", "questions", "manifest"):
        source = HERE / f"{name}.json"
        (tmp_path / source.name).write_text(source.read_text(encoding="utf-8"),
                                           encoding="utf-8", newline="\r\n")
    assert load(tmp_path) == load()
    path = tmp_path / "questions.json"
    rows = read(path)
    rows[0]["reference"] = "a better answer after looking at rankings"
    write(path, rows)
    with pytest.raises(ValueError, match="questions changed"):
        load(tmp_path)


@pytest.mark.parametrize("change", ["id", "quote", "absent", "multi", "leak", "duplicate"])
def test_bad_labels(data, change):
    _, ps, qs = data
    if change == "id":
        qs[0].id = qs[1].id
    elif change == "quote":
        qs[0].evidence[ps[0].id] = "This is not in the passage"
    elif change == "absent":
        qs[0].evidence = {"absent": "excerpt"}
    elif change == "multi":
        qs[15].evidence.popitem()
    elif change == "leak":
        qs[-1].reference = "invented"
    else:
        ps[1].id = ps[0].id
    with pytest.raises(ValueError):
        fixture.validate(ps, qs)


def test_duplicate_json_keys_fail(tmp_path):
    path = tmp_path / "file.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        read(path)


def test_scores_use_macro_recall_and_misses_count():
    pairs = [({"a", "b"}, ["a", "x", "b"]), ({"z"}, ["x", "y", "w", "v", "t", "z"]),
             ({"c"}, ["x", "c"])]
    scores = retrieval.scores(pairs)
    assert scores["recall@1"] == pytest.approx(1 / 6)
    assert scores["hit@1"] == pytest.approx(1 / 3)
    assert scores["all@1"] == 0
    assert scores["mrr@5"] == 0.5
    assert scores["multi_all@5"] == 1
    assert scores["all@5"] == pytest.approx(2 / 3)


def test_nearest_rank():
    assert retrieval.latency([{"ms": i} for i in range(20, 0, -1)]) == {
        "p50_ms": 10, "p95_ms": 19,
    }
    with pytest.raises(ValueError):
        retrieval.latency([{"ms": float("nan")}])


@pytest.mark.parametrize("change", ["missing", "unknown", "duplicate", "stale", "pipeline"])
def test_rankings_must_match_all_answerable_questions(data, change):
    manifest, ps, qs = data
    run = read(HERE / "baseline.json")
    rank = run["rows"][0]["dense"]
    if change == "missing":
        run["rows"].pop()
    elif change == "unknown":
        rank[0] = "unknown-id"
    elif change == "duplicate":
        rank[0] = rank[1]
    elif change == "pipeline":
        run["environment"]["pipeline"] = "wrong"
    else:
        run["environment"]["manifest"] = "old"
    with pytest.raises(ValueError):
        retrieval.report(run, ps, qs, manifest)


def test_real_index_only_contains_passages_and_production_order_is_preserved(
    data, monkeypatch, tmp_path
):
    import huggingface_hub
    from app.retrieval import embeddings, hybrid

    manifest, ps, qs = data
    monkeypatch.chdir(tmp_path)
    fetch = Mock(return_value="unused")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    embed = Mock()
    embed.embed_documents.return_value = [[float(i), 1.0] for i in range(40)]
    embed.embed_text.return_value = [0.0, 1.0]
    monkeypatch.setattr(embeddings, "EmbeddingModel", Mock(return_value=embed))
    ranker = Mock()
    ranker.rerank.side_effect = lambda query, chunks, top_k: [
        (c, 0.1) for c in reversed(chunks[:top_k])
    ]
    monkeypatch.setattr(hybrid, "CrossEncoderReranker", Mock(return_value=ranker))
    with retrieval.search_index(manifest, ps) as engine:
        embed.embed_documents.assert_called_once_with([p.text for p in ps])
        original = engine.rrf
        rows = retrieval.measure(engine, [qs[0], qs[-1]], manifest["pipeline"])
        assert engine.rrf is original
        embed.embed_text.assert_called_once_with(qs[0].question)
        assert rows[0]["dense"] == [p.id for p in ps[:5]]
        assert rows[0]["reranked"] == rows[0]["rrf"][::-1]
        assert len(rows) == 1
        assert len(ranker.rerank.call_args.kwargs["chunks"]) == 10
    assert not (tmp_path / "data").exists()
    assert [c.kwargs["revision"] for c in fetch.call_args_list] == [
        m["revision"] for m in manifest["models"].values()
    ]


def test_pipeline_drift_blocks_new_runs(monkeypatch, data):
    monkeypatch.setattr(retrieval, "source_digest", lambda: "different")
    with pytest.raises(ValueError, match="differs"):
        retrieval.environment(data[0])


def result(abstain=False):
    return {
        "verification_status": "not_run" if abstain else "supported",
        "abstained": abstain, "abstention_reason": "model_abstained" if abstain else None,
        "answer": "withheld draft" if abstain else "Jetty C at 09:45. [S1]",
        "citations": [1],
        "results": [(SimpleNamespace(id="crossings-1"), 0.4)],
        "prompt": "DO NOT SAVE",
    }


@pytest.mark.parametrize("failure", ["provider", "verifier"])
def test_technical_failures_remain_pending_and_resume_once(tmp_path, data, failure):
    _, ps, qs = data
    subset = [qs[0], qs[-1]]
    path = tmp_path / "run.json"
    fail = (RuntimeError("secret provider text") if failure == "provider"
            else {**result(True), "verification_status": "error"})
    pipe = Mock()
    pipe.ask.side_effect = [result(), fail, result(True)]
    env = {"manifest": MANIFEST}
    run = {"rows": {}, "environment": env}
    with pytest.raises(RuntimeError, match="pending") as caught:
        generation.collect(pipe, subset, run, path)
    assert "secret" not in str(caught.value)
    saved = generation.load_run(path, subset, env)
    assert list(saved["rows"]) == ["o001"]
    with pytest.raises(ValueError, match="Incomplete"):
        generation.summarize(subset, saved, tmp_path / "review.json", ps)
    with pytest.raises(ValueError, match="Incompatible"):
        generation.load_run(path, subset, {**env, "python": "changed"})
    generation.collect(pipe, subset, saved, path)
    generation.collect(pipe, subset, saved, path)
    assert [c.args[0] for c in pipe.ask.call_args_list] == [
        qs[0].question, qs[-1].question, qs[-1].question
    ]
    assert all(s not in path.read_text(encoding="utf-8")
               for s in ("secret", "withheld draft", "DO NOT SAVE"))
    saved["rows"]["o001"]["answer"] = "edited"
    write(path, saved)
    with pytest.raises(ValueError, match="damaged"):
        generation.load_run(path, subset)


def test_live_wiring_offline_and_manual_grades_persist(data, tmp_path, monkeypatch):
    from app.generation import nemotron_llm

    manifest, ps, qs = data
    subset = [qs[0], qs[-1]]
    # A future application change should block a real baseline run, not the mock suite.
    monkeypatch.setattr(generation, "environment", lambda m: {"manifest": MANIFEST})
    engine = Mock()
    engine.search.return_value = [(ps[0], 0.95)]
    monkeypatch.setattr(generation, "search_index", lambda *args: nullcontext(engine))
    llm = Mock()
    llm.generate.side_effect = [
        "Jetty C at 09:45 on Saturdays. [S1]",
        json.dumps({"relevant": True, "faithful": True,
                    "groups": {"C1": {"supported": True, "quotes": {"[S1]": ps[0].text}}}}),
        "I don't have enough information in the provided documents to answer this question.",
    ]
    client = Mock(return_value=llm)
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", client)
    summary = generation.live(manifest, ps, subset, tmp_path)
    assert summary["decision_agreement"] == 1
    assert summary["correct_abstentions"] == 1
    assert summary["answers_to_review"] == 1
    assert summary["human_review"]["correct"]["graded"] == 0
    review = tmp_path / "review.json"
    forms = read(review)
    record = forms["answers"]["o001"]
    assert record["context"]["S1"]["cited"]
    record["grades"].update(correct=True, faithful=False)
    write(review, forms)
    summary = generation.live(manifest, ps, subset, tmp_path)
    assert summary["human_review"]["correct"] == {"passed": 1, "graded": 1}
    assert summary["human_review"]["faithful"] == {"passed": 0, "graded": 1}
    client.assert_called_once_with(**manifest["generation"])
    llm.close.assert_called_once()
    assert llm.generate.call_count == 3
    assert qs[0].reference not in llm.generate.call_args_list[0].args[0]


def test_wrong_decisions_and_stale_reviews(data, tmp_path):
    _, ps, qs = data
    subset = [qs[0], qs[-1]]
    run = {"rows": {qs[0].id: generation.decision(result(True), 10),
                    qs[-1].id: generation.decision(result(), 30)}}
    forms = generation.make_review(ps, subset, run)
    path = tmp_path / "review.json"
    write(path, forms)
    report = generation.summarize(subset, run, path, ps)
    assert report["false_abstentions"] == report["missed_abstentions"] == 1
    assert report["decision_agreement"] == 0
    for key, value in (("answer", "rewritten"), ("grades", dict.fromkeys(generation.GRADES, 1))):
        altered = deepcopy(forms)
        altered["answers"][qs[-1].id][key] = value
        with pytest.raises(ValueError):
            generation.review_counts(altered, forms)
    with pytest.raises(ValueError, match="match"):
        generation.review_counts({**forms, "run_sha256": "wrong"}, forms)
