"""Synthetic decisions only. No real run, model download or credentials."""

import json
from unittest.mock import Mock

import pytest

from app.generation import nemotron_llm
from evaluation.day8 import replay, second_pass
from evaluation.day8.fixture import MANIFEST, digest, load, read
from evaluation.day8.generation import make_review
from evaluation.day8.storage import write


@pytest.fixture
def sample(tmp_path, monkeypatch):
    manifest, ps, qs = load()
    # One released answer in each answerability class. All other rows abstain.
    ids = [ps[i].id for i in (1, 2, 0, 3, 4)]
    rows = {}
    for q in qs:
        released = q in (qs[0], qs[-1])
        rows[q.id] = {
            "abstained": not released,
            "answer": ps[0].text + " [S3]" if released else None,
            "citations": [3] if released else [],
            "reason": None if released else "model_abstained",
            "sources": ids.copy(),
            "verification": "supported" if released else "not_run",
            "ms": 25,
        }
    env = {"manifest": MANIFEST, "pipeline": manifest["pipeline_sha256"]}
    run = {"environment": env, "rows": rows, "rows_sha256": digest(rows)}
    original = tmp_path / "original"
    write(original / "run.json", run)
    write(original / "review.json", make_review(ps, qs, run))
    path = tmp_path / "extra" / "replay.json"
    llm = Mock()
    client = Mock(return_value=llm)
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", client)
    monkeypatch.setattr(replay, "source_digest", lambda: manifest["pipeline_sha256"])
    return manifest, ps, qs, run, original, path, client


def response(ps, **values):
    return json.dumps({
        "determinate": True, "complete": True, "consistent": True, "faithful": True,
        "groups": {"C1": {"supported": True, "quotes": {"[S3]": ps[0].text}}},
        **values,
    })


def test_default_and_incomplete_report_are_offline(sample, capsys):
    _, _, _, _, original, path, client = sample
    replay.main([], original=original, path=path)
    output = capsys.readouterr().out
    assert '"eligible": 2' in output and '"pending": 2' in output
    assert '"unchanged_abstentions": 48' in output
    with pytest.raises(ValueError, match="Incomplete replay"):
        replay.main(["--report"], original=original, path=path)
    assert not path.parent.exists()
    client.assert_not_called()


def test_only_cited_text_reaches_model_and_labels_cannot_change_payload(sample):
    manifest, ps, qs, run, *_ = sample
    data = replay.prepare(run, manifest, ps, qs)
    assert list(data) == [qs[0].id, qs[-1].id]
    first = data[qs[0].id]
    assert first.keys() == {"question", "answer", "groups"}
    assert first["groups"]["C1"]["sources"] == {"[S3]": ps[0].text}
    assert first["question"] == qs[0].question
    qs[0].reference = "private grade"
    qs[0].evidence = {"different": "different quote"}
    qs[0].category = "missing"
    qs[0].reason = "hidden explanation"
    assert replay.prepare(run, manifest, ps, qs) == data


@pytest.mark.parametrize("flag", ["determinate", "complete", "consistent", "faithful"])
def test_each_failed_check_is_a_veto(sample, flag):
    manifest, ps, qs, run, *_ = sample
    payload = replay.prepare(run, manifest, ps, qs)[qs[0].id]
    llm = Mock()
    llm.generate.return_value = response(ps, **{flag: False})
    out = second_pass.judge(llm, payload)
    assert {name for name, value in out.items() if not value} == {flag}
    prompt = llm.generate.call_args.args[0]
    assert json.loads(prompt.split("Input JSON:\n")[1]) == payload
    llm.generate.assert_called_once()


def test_non_verbatim_support_is_vetoed_even_if_the_model_says_yes(sample):
    manifest, ps, qs, run, *_ = sample
    payload = replay.prepare(run, manifest, ps, qs)[qs[0].id]
    llm = Mock()
    llm.generate.return_value = response(
        ps, groups={"C1": {"supported": True, "quotes": {"[S3]": "invented excerpt"}}}
    )
    assert second_pass.judge(llm, payload)["citations_correct"] is False


@pytest.mark.parametrize("bad", ["stale", "edited", "partial", "missing", "duplicate",
                                 "marker", "different", "abstention", "error", "tail"])
def test_invalid_original_never_starts_provider(sample, bad):
    _, _, qs, run, original, path, client = sample
    row = run["rows"][qs[0].id]
    if bad == "stale":
        run["environment"]["pipeline"] = "wrong"
    elif bad == "edited":
        row["ms"] += 1
    elif bad == "partial":
        run["rows"].pop(qs[-1].id)
    elif bad == "missing":
        row["sources"][0] = "unknown"
    elif bad == "duplicate":
        row["sources"][0] = row["sources"][1]
    elif bad == "marker":
        row.update(answer="Broken [S0]", citations=[0])
    elif bad == "different":
        row["citations"] = [1]
    elif bad == "abstention":
        run["rows"][qs[1].id]["answer"] = "withheld"
    elif bad == "error":
        row["verification"] = "error"
    else:
        row["answer"] += " Uncited claim."
    if bad != "edited":
        run["rows_sha256"] = digest(run["rows"])
    write(original / "run.json", run)
    with pytest.raises(ValueError):
        replay.main(["--run"], original=original, path=path)
    client.assert_not_called()
    assert not path.exists()


@pytest.mark.parametrize("error", ["provider", "duplicate", "empty", "boolean", "group", "extra"])
def test_errors_stay_pending_and_done_rows_are_skipped(sample, error, capsys):
    manifest, ps, qs, run, original, path, client = sample
    bad = {
        "provider": RuntimeError("private provider detail"),
        "duplicate": response(ps).replace('{"determinate":', '{"determinate":false,"determinate":'),
        "empty": "",
        "boolean": response(ps, complete=1),
        "group": response(ps, groups={}),
        "extra": response(ps, comment="extra"),
    }[error]
    before = {p: p.read_bytes() for p in original.iterdir()}
    llm = client.return_value
    llm.generate.side_effect = [response(ps), bad, response(ps, determinate=False)]
    with pytest.raises(RuntimeError, match="pending") as exc:
        replay.main(["--run"], original=original, path=path)
    assert "private" not in str(exc.value)
    assert list(read(path)["rows"]) == [qs[0].id]
    assert ps[0].text not in path.read_text(encoding="utf-8")
    replay.main(["--run"], original=original, path=path)
    replay.main(["--run"], original=original, path=path)
    assert llm.generate.call_count == 3 and client.call_count == 2
    assert llm.close.call_count == 2
    capsys.readouterr()
    replay.main(["--report"], original=original, path=path)
    report = json.loads(capsys.readouterr().out)
    assert report["missed_abstentions_prevented"] == [qs[-1].id]
    assert report["new_false_abstentions"] == []
    assert report["decision_change_pp"] == 2
    assert report["withheld_review"]["correct"]["graded"] == 0
    assert report["with_second_pass"]["false_abstentions"] == 29
    assert before == {p: p.read_bytes() for p in original.iterdir()}
    assert client.call_count == 2


def test_paired_losses_do_not_disappear_in_an_unchanged_total(sample, capsys):
    _, ps, qs, _, original, path, client = sample
    client.return_value.generate.side_effect = [response(ps, consistent=False),
                                               response(ps, determinate=False)]
    replay.main(["--run"], original=original, path=path)
    capsys.readouterr()
    review = read(original / "review.json")
    review["answers"][qs[0].id]["grades"]["correct"] = True
    review["answers"][qs[-1].id]["grades"]["correct"] = False
    write(original / "review.json", review)
    replay.main(["--report"], original=original, path=path)
    result = json.loads(capsys.readouterr().out)
    assert result["decision_change_pp"] == 0
    assert result["missed_abstentions_prevented"] == [qs[-1].id]
    assert result["new_false_abstentions"] == [qs[0].id]
    assert result["withheld_review"]["correct"] == {"passed": 1, "graded": 2}
    assert result["withheld_review"]["faithful"] == {"passed": 0, "graded": 0}
    review["answers"][qs[0].id]["answer"] = "manually changed"
    write(original / "review.json", review)
    with pytest.raises(ValueError, match="Only edit grades"):
        replay.main(["--report"], original=original, path=path)
    client.assert_called_once()


@pytest.mark.parametrize("mismatch", ["run", "prompt", "digest", "checks", "timing"])
def test_stale_or_damaged_replay_never_spends_calls(sample, mismatch):
    manifest, ps, qs, run, original, path, client = sample
    client.return_value.generate.return_value = response(ps)
    replay.main(["--run"], original=original, path=path)
    saved = read(path)
    if mismatch == "run":
        run["rows"][qs[0].id]["ms"] += 1
        run["rows_sha256"] = digest(run["rows"])
        write(original / "run.json", run)
    elif mismatch == "prompt":
        saved["binding"]["judge_sha256"] = "old"
    elif mismatch == "digest":
        saved["rows_sha256"] = "edited"
    else:
        first = saved["rows"][qs[0].id]
        if mismatch == "checks":
            first["checks"]["complete"] = 1
        else:
            first["ms"] = -1
        saved["rows_sha256"] = digest(saved["rows"])
    write(path, saved)
    with pytest.raises(ValueError):
        replay.main(["--run"], original=original, path=path)
    client.assert_called_once()


def test_local_source_drift_prevents_calls(sample, monkeypatch):
    _, _, _, _, original, path, client = sample
    monkeypatch.setattr(replay, "source_digest", lambda: "changed")
    with pytest.raises(ValueError, match="Application sources"):
        replay.main(["--run"], original=original, path=path)
    client.assert_not_called()


def test_all_abstentions_require_no_calls_or_grades(sample, capsys):
    _, _, qs, run, original, path, client = sample
    for key in (qs[0].id, qs[-1].id):
        run["rows"][key] = run["rows"][qs[1].id].copy()
    run["rows_sha256"] = digest(run["rows"])
    write(original / "run.json", run)
    (original / "review.json").unlink()
    replay.main(["--run"], original=original, path=path)
    replay.main(["--report"], original=original, path=path)
    assert capsys.readouterr().out.count('"completed_judgments": 0') == 2
    client.assert_not_called()
    assert not path.exists()
