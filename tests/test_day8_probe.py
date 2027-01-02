"""Exercise both prompts and the actual replay parser with a fake provider."""

import json
from unittest.mock import Mock

import pytest

from app.generation import nemotron_llm
from evaluation.day8 import probe, second_pass
from evaluation.day8.fixture import HERE, read


def response(*, supported=True, quote=None):
    return json.dumps({
        "determinate": supported,
        "complete": True,
        "consistent": True,
        "faithful": supported,
        "groups": {"C1": {"supported": supported, "quotes": {"[S1]": quote}}},
    })


@pytest.fixture
def client(monkeypatch):
    provider = Mock()
    monkeypatch.setattr(nemotron_llm, "NemotronLLM", provider)
    return provider


def test_plan_requires_no_key_or_saved_results(client, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    probe.main([])
    assert "No model calls" in capsys.readouterr().out
    client.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_four_calls_vary_only_format_within_each_pair(client, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    original = second_pass.RUBRIC
    direct = response(quote=probe.SOURCES["confirmed"])
    uncertain = response(supported=False)
    llm = client.return_value
    llm.generate.side_effect = [direct, direct, uncertain, uncertain]
    probe.main(["--run"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    prompts = [c.args[0] for c in llm.generate.call_args_list]
    assert len(rows) == len(prompts) == 4
    assert [r["case"] for r in rows] == ["confirmed"] * 2 + ["conditional"] * 2
    assert [r["accepted"] for r in rows] == [True, True, False, False]
    assert all(r["accepted"] == r["expected_accept"] and not r["local_vetoes"] for r in rows)
    assert rows[0]["raw"] == direct
    for first, second in ((0, 1), (3, 2)):
        assert rows[first]["prompt"] == "original"
        assert rows[second]["prompt"] == "schema_only"
        assert prompts[first].startswith(original)
        assert prompts[first].replace(probe.EXAMPLE, probe.SCHEMA) == prompts[second]
        payload = json.loads(prompts[first][len(original):])
        assert set(payload) == {"question", "answer", "groups"}
        assert payload["question"] == probe.QUESTION and payload["answer"] == probe.ANSWER
        source = probe.SOURCES[rows[first]["case"]]
        assert payload["groups"]["C1"]["sources"] == {"[S1]": source}
    assert second_pass.RUBRIC == original
    client.assert_called_once_with(**read(HERE / "manifest.json")["generation"])
    llm.close.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_quote_veto_is_distinct_from_judge_rejection():
    _, _, rubric, payload = next(probe.cases())
    llm = Mock()
    llm.generate.return_value = response(quote="made up quotation")
    verdict = probe.inspect_verdict(llm, rubric, payload)
    assert verdict["failed"] == verdict["local_vetoes"] == ["citations_correct"]
    assert verdict["accepted"] is False
    llm.generate.return_value = response(supported=False)
    verdict = probe.inspect_verdict(llm, rubric, payload)
    assert "determinate" in verdict["failed"]
    assert verdict["local_vetoes"] == []


@pytest.mark.parametrize("bad", ["plain text", '{"consistent": true}', '{"x": 1, "x": 2}'])
def test_malformed_judgment_cannot_pass_as_a_correct_rejection(bad):
    _, _, rubric, payload = next(probe.cases())
    llm = Mock()
    llm.generate.return_value = bad
    result = probe.inspect_verdict(llm, rubric, payload)
    assert result == {"raw": bad, "accepted": None, "error": "invalid_verdict"}


def test_provider_failure_stops_without_echoing_request(client, capsys):
    llm = client.return_value
    llm.generate.side_effect = RuntimeError("sensitive request detail")
    with pytest.raises(SystemExit, match="Probe stopped") as exc:
        probe.main(["--run"])
    assert "sensitive" not in str(exc.value) + capsys.readouterr().out
    llm.generate.assert_called_once()
    llm.close.assert_called_once()


def test_changed_example_cannot_silently_repeat_same_prompt(monkeypatch):
    monkeypatch.setattr(second_pass, "RUBRIC", "changed input")
    with pytest.raises(RuntimeError, match="instructions changed"):
        list(probe.cases())
