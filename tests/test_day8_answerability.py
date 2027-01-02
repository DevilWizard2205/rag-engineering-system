"""Synthetic answerability checks. No API keys, live results or network."""

import json
from unittest.mock import Mock

import pytest

from app.generation import nemotron_llm
from evaluation.day8 import answerability as check
from evaluation.day8.fixture import MANIFEST, digest, load, read
from evaluation.day8.storage import write


@pytest.fixture
def sample(tmp_path, monkeypatch):
    config, ps, qs = load()
    sources = [p.id for p in ps[:5]]
    rows = {}
    for q in qs:
        # One single-source and one multi-source answer, with opposite labels.
        markers = {qs[0].id: [2], qs[-1].id: [1, 4]}.get(q.id, [])
        rows[q.id] = {
            "abstained": not markers,
            "answer": "Draft " + "".join(f"[S{i}]" for i in markers) if markers else None,
            "citations": markers, "sources": sources.copy(), "ms": 1,
            "reason": None if markers else "model_abstained",
            "verification": "supported" if markers else "not_run",
        }
    env = {"manifest": MANIFEST, "pipeline": config["pipeline_sha256"]}
    run = {"environment": env, "rows": rows, "rows_sha256": digest(rows)}
    original = tmp_path / "original"
    write(original / "run.json", run)
    path = tmp_path / "separate" / "judgments.json"
    provider = Mock(return_value=Mock())
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", provider)
    monkeypatch.setattr(check, "source_digest", lambda: config["pipeline_sha256"])
    return config, ps, qs, run, original, path, provider


def test_question_and_citations_only_in_source_number_order(sample):
    config, ps, qs, run, *_ = sample
    expected = {
        qs[0].id: f"{check.TASK}\nQuestion: {qs[0].question}\nPassage: {ps[1].text}",
        qs[-1].id: f"{check.TASK}\nQuestion: {qs[-1].question}\nPassage: {ps[0].text}\n\n{ps[3].text}",
    }
    assert check.prepare(run, config, ps, qs) == expected
    run["rows"][qs[-1].id]["answer"] = "Changed [S4] second claim [S1][S4]"
    qs[0].reference = "private"
    qs[0].category = "missing"
    qs[0].reason = "private"
    assert check.prepare(run, config, ps, qs) == expected


def test_offline_default_and_incomplete_report(sample, capsys):
    *_, original, path, provider = sample
    check.main([], original=original, path=path)
    assert '"pending": 2' in capsys.readouterr().out
    with pytest.raises(ValueError, match="Incomplete"):
        check.main(["--report"], original=original, path=path)
    provider.assert_not_called()
    assert not path.parent.exists()


@pytest.mark.parametrize("bad", ["", "UNKNOWN.", "ENOUGH or UNKNOWN", RuntimeError("private")])
def test_failed_call_is_pending_and_resume_does_not_repeat_success(sample, bad, capsys):
    config, ps, qs, run, original, path, provider = sample
    src = original / "run.json"
    before = src.read_bytes()
    llm = provider.return_value
    llm.generate.side_effect = ["\n enough ", bad, "UNKNOWN"]
    with pytest.raises(RuntimeError, match="pending") as err:
        check.main(["--run"], original=original, path=path)
    assert "private" not in str(err.value)
    assert list(read(path)["rows"]) == [qs[0].id]
    check.main(["--run"], original=original, path=path)
    check.main(["--run"], original=original, path=path)
    assert provider.call_count == 2 and llm.close.call_count == 2
    prompts = check.prepare(run, config, ps, qs)
    first, second = prompts.values()
    assert [call.args[0] for call in llm.generate.call_args_list] == [first, second, second]
    assert "Draft" not in path.read_text() and ps[1].text not in path.read_text()
    assert src.read_bytes() == before
    capsys.readouterr()
    check.main(["--report"], original=original, path=path)
    report = json.loads(capsys.readouterr().out)
    assert "pilot" not in report and report["timed_judgments"] == 2
    full = report["full_benchmark"]
    assert full["misses_prevented"] == 1 and full["new_false_abstentions"] == 0
    assert full["decision_change_pp"] == 2 and provider.call_count == 2


def test_v1_pilot_checkpoint_reproduces_paired_gains_and_losses(sample, capsys):
    config, ps, qs, run, original, path, provider = sample
    prompts = check.prepare(run, config, ps, qs)
    pilot = {qs[0].id: (ps[1].id, "UNKNOWN")}
    binding = digest([run, prompts, config["generation"], pilot])
    rows = {qs[-1].id: {"token": "UNKNOWN", "ms": 12.3}}
    write(path, {"pilot": {qs[0].id: "UNKNOWN"}, "binding": binding, "rows": rows,
                 "rows_digest": digest(rows)})
    before = path.read_bytes()
    for flag in ("--report", "--run"):
        check.main([flag], original=original, path=path)
        result = json.loads(capsys.readouterr().out)
        assert result["pilot"]["new_false_abstentions"] == 1
        assert result["pilot"]["original"]["agreement"] == "1/1"
        assert result["remaining_judgments"]["misses_prevented"] == 1
        assert result["remaining_judgments"]["original"]["agreement"] == "0/1"
        full = result["full_benchmark"]
        assert full["decision_change_pp"] == 0
        assert full["new_false_abstentions"] == full["misses_prevented"] == 1
        assert result["timed_judgments"] == 1
    assert path.read_bytes() == before
    provider.assert_not_called()


@pytest.mark.parametrize("change", ["pilot", "prompt", "digest", "timing", "token", "order", "run"])
def test_stale_or_invalid_saved_state_blocks_pending_calls(sample, change, monkeypatch):
    _, _, qs, run, original, path, provider = sample
    provider.return_value.generate.side_effect = ["ENOUGH", "bad reply"]
    with pytest.raises(RuntimeError):
        check.main(["--run"], original=original, path=path)
    saved = read(path)
    rows = saved["rows"]
    if change == "pilot":
        saved["pilot"][qs[0].id] = "UNKNOWN"
    if change == "prompt":
        monkeypatch.setattr(check, "TASK", "other instructions")
    if change == "timing":
        rows[qs[0].id]["ms"] = -1
    if change == "token":
        rows[qs[0].id]["token"] = "yes"
    if change == "order":
        rows[qs[-1].id] = rows.pop(qs[0].id)
    if change == "run":
        run["rows"][qs[0].id]["ms"] += 1
        run["rows_sha256"] = digest(run["rows"])
        write(original / "run.json", run)
    saved["rows_digest"] = "changed" if change == "digest" else digest(rows)
    write(path, saved)
    with pytest.raises(ValueError):
        check.main(["--run"], original=original, path=path)
    provider.assert_called_once()


def test_changed_sources_stop_calls_and_abstentions_are_untouched(sample, monkeypatch, capsys):
    _, _, qs, run, original, path, provider = sample
    monkeypatch.setattr(check, "source_digest", lambda: "other code")
    with pytest.raises(ValueError, match="Application sources"):
        check.main(["--run"], original=original, path=path)
    for q in qs:
        run["rows"][q.id] = run["rows"][qs[1].id].copy()
    run["rows_sha256"] = digest(run["rows"])
    write(original / "run.json", run)
    check.main(["--run"], original=original, path=path)
    result = json.loads(capsys.readouterr().out)
    assert result["timed_judgments"] == 0 and result["extra_judge_timing"] is None
    assert result["full_benchmark"]["with_answerability"]["answers"] == 0
    assert not path.exists()
    provider.assert_not_called()
