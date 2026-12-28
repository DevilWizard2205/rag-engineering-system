import json
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from app.generation.citation_repair import propose, RepairFormatError
from evaluation import compare_repair as replay


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.chunks = {"a": "The park opens at noon.", "b": "The park closes at dusk.",
                       "c": "Pets are allowed.", "d": "Entry is free.", "e": "Bikes are allowed."}
        self.results = [(SimpleNamespace(text=t), None) for t in self.chunks.values()]
        self.text = self.chunks["a"]
        self.raw = {"raw_answer": self.text, "retrieved_sources": list(self.chunks)}

    def plan(self, output, text=None):
        self.llm.generate.return_value = output
        return propose(self.llm, "When?", text or self.text, self.results)

    def test_one_sentence_five_passages(self):
        self.assertEqual(self.plan('{"C1":[1]}'), self.text + " [S1]")
        prompt = self.llm.generate.call_args.args[0]
        header, data = prompt.split("Input JSON:\n")
        self.assertTrue(header.strip().endswith('{"C1": []}'))
        self.assertEqual(json.loads(data)["sentences"], {"C1": self.text})
        self.assertEqual(len(json.loads(data)["sources"]), 5)

    def test_reordered_keys_preserve_draft_order(self):
        pair = self.text + " " + self.chunks["b"]
        self.assertEqual(self.plan('{"C2":[2],"C1":[1]}', pair),
                         self.text + " [S1] " + self.chunks["b"] + " [S2]")

    def test_missing_evidence_abstains(self):
        self.assertIsNone(self.plan('{"C1":[]}'))
        pair = self.text + " " + self.chunks["b"]
        self.assertIsNone(self.plan('{"C1":[1],"C2":[]}', pair))

    def test_invalid_mappings_rejected(self):
        for output in ['{"C2":[1]}', '{"C1":[1],"C1":[2]}', '{"C1":[1],"C2":[]}',
                       '{"C1":[0]}', '{"C1":[6]}', '{"C1":[true]}', '{"C1":["1"]}',
                       '{"C1":[1,1]}', '{"C1":1}', '{"C1":null}', '{"C1":"new text"}']:
            with self.subTest(output=output), self.assertRaises(RepairFormatError):
                self.plan(output)

    def test_padded_response_is_never_guessed(self):
        self.llm.generate.return_value = "[[1], [], [], [], []]"
        result = replay.replay("When?", self.raw, self.chunks, self.llm)
        self.assertEqual(result["error"], "RepairFormatError")
        self.assertIn("Source list count expected 1, received 5", result["detail"])
        self.assertIsNone(result["candidate"])
        self.llm.generate.assert_called_once()

    def test_replay_requires_verification(self):
        self.llm.generate.side_effect = [
            '{"C1":[1]}',
            json.dumps({"relevant": True, "faithful": True,
                        "groups": {"C1": {"supported": True, "quotes": {"[S1]": self.text}}}})
        ]
        result = replay.replay("When?", self.raw, self.chunks, self.llm)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["citations"], [1])
        self.assertEqual(replay.OUT.name, "repair_replay_v2")
