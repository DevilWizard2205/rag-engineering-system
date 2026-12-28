import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from evaluation import compare_repair as c


def verdict(supported=True):
    return json.dumps({
        "relevant": True, "faithful": supported,
        "groups": {"C1": {"supported": supported,
                          "quotes": {"[S2]": "Trees grow." if supported else None}}},
    })


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = c.read(c.QUESTIONS)
        self.chunks = {i: t for q in self.rows for i, t in q.get("evidence", {}).items()}
        self.chunks.update({"first": "Clouds move.", "second": "Trees grow."})
        for i in range(55 - len(self.chunks)):
            self.chunks[str(i)] = "Extra"
        self.base = {"signature": c.fingerprint({
            "questions": self.rows, "chunks": self.chunks, "top_k": [10, 5], "verification": True,
        }), "results": {}}
        for q in self.rows:
            abstain = q["should_abstain"]
            self.base["results"][q["id"]] = {
                "abstained": abstain, "raw_answer": "Trees grow.",
                "abstention_reason": "model_abstained" if abstain else None,
                "retrieved_sources": ["first", "second"], "latency_seconds": 1.0,
                "verification_status": "not_run" if abstain else "supported",
            }
        # A repair could help one case and hurt the other.
        for key in ("h001", "h031"):
            self.base["results"][key].update(
                abstained=True, abstention_reason="missing_citations", verification_status="not_run")
        self.model = Mock()
        self.factory = Mock(return_value=self.model)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "results"

    def go(self, run=True):
        with redirect_stdout(io.StringIO()) as log:
            value = c.execute(self.rows, self.chunks, self.base, self.out, run, self.factory)
        return value, log.getvalue()

    def test_validation_is_offline(self):
        code, text = self.go(False)
        self.assertEqual(code, 0)
        self.assertIn("Eligible: 2", text)
        self.factory.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_no_labels_and_no_baseline_changes(self):
        original = c.fingerprint(self.base)
        self.model.generate.side_effect = ["[[2]]", verdict(), "[]"]
        code, text = self.go()
        self.assertEqual(code, 0)
        self.assertEqual(self.model.generate.call_count, 3)
        self.assertEqual(original, c.fingerprint(self.base))
        self.assertIn("50/50 (100.0%)", text)
        self.assertIn("Added model calls 3", text)
        payload = json.loads(self.model.generate.call_args_list[0].args[0].split("Input JSON:\n")[1])
        self.assertEqual(set(payload), {"question", "sentences", "sources"})
        self.assertEqual(payload["sources"], {"1": "Clouds move.", "2": "Trees grow."})
        review = c.read(self.out / "review.json")
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["sources"]["S2"]["id"], "second")
        self.assertEqual(self.go()[0], 0)
        self.factory.assert_called_once()

    def test_negative_case_can_regress_and_rejection_stays_blocked(self):
        self.model.generate.side_effect = ["[[2]]", verdict(False), "[[2]]", verdict()]
        code, text = self.go()
        self.assertEqual(code, 0)
        self.assertIn("48/50 (96.0%)", text)
        self.assertIn("New answers on questions requiring abstention 1", text)
        self.assertIn("Rejected 1", text)
        self.assertEqual(c.read(self.out / "review.json")[0]["id"], "h031")

    def test_failure_does_not_count_as_a_refusal(self):
        self.model.generate.side_effect = ["[]", TimeoutError("sensitive"), "[]"]
        self.assertEqual(self.go()[0], 1)
        self.assertFalse((self.out / "summary.md").exists())
        self.assertNotIn("sensitive", (self.out / "attempts.json").read_text())
        code, text = self.go()
        self.assertEqual(code, 0)
        self.assertEqual(self.model.generate.call_count, 3)
        self.assertIn("including errors used 3", text)

    def test_reject_changed_index_and_partial_run(self):
        self.chunks["second"] = "Modified"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.go()
        self.chunks["second"] = "Trees grow."
        del self.base["results"]["h003"]
        with self.assertRaisesRegex(ValueError, "complete"):
            self.go()
        self.factory.assert_not_called()

    def test_no_mixing_of_saved_runs(self):
        self.model.generate.return_value = "[]"
        self.go()
        self.base["results"]["h001"]["raw_answer"] = "Different draft"
        with self.assertRaisesRegex(ValueError, "changed"):
            self.go()
        self.factory.assert_called_once()
