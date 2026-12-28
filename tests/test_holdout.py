import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import sys

from evaluation import holdout as h


def response():
    return dict(answer="A [S1]", raw_answer="A [S1]", citations=[1],
                citation_validation={"all_valid": True}, confidence=0.8,
                retrieval_confidence=0.9, verification_checks={},
                verification_status="supported", verification_error=None,
                abstained=False, abstention_reason=None,
                results=[(SimpleNamespace(id="observability_chunk_0"), 2.0)])


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(h.QUESTIONS.read_text(encoding="utf-8"))
        self.old = json.loads((h.BASE / "golden_questions.json").read_text(encoding="utf-8"))
        self.chunks = {key: text for q in self.rows for key, text in q.get("evidence", {}).items()}
        for i in range(55 - len(self.chunks)):
            self.chunks[f"fixture_{i}"] = "Unused text"
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run.json"

    def test_dataset_structure(self):
        h.validate(self.rows, self.old, self.chunks)
        self.assertEqual(sum(q["should_abstain"] for q in self.rows), 20)

    def test_duplicate_and_wrong_text(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            h.validate(self.rows, [{"question": self.rows[0]["question"].upper()}], self.chunks)
        self.chunks[self.rows[0]["expected_sources"][0]] = "Wrong passage"
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            h.validate(self.rows, self.old, self.chunks)

    def test_inconsistent_label(self):
        self.rows[-1]["should_abstain"] = False
        with self.assertRaisesRegex(ValueError, "abstention label"):
            h.validate(self.rows, self.old, self.chunks)

    def test_default_command_only_validates(self):
        db = Mock()
        db.PersistentClient.return_value.get_collection.return_value.get.return_value = {
            "ids": list(self.chunks), "documents": list(self.chunks.values())}
        with patch.dict(sys.modules, {"chromadb": db}), patch.object(sys, "argv", ["holdout"]), \
                patch.object(Path, "is_dir", return_value=True), patch.object(h, "run") as run, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(h.main(), 0)
            run.assert_not_called()

    def test_resume_only_failed_questions(self):
        pipeline = Mock()
        pipeline.ask.side_effect = [response(), TimeoutError(), response()]
        rows = self.rows[:2]
        factory = Mock(return_value=pipeline)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(h.run(rows, self.chunks, None, self.out, factory), 1)
            saved = json.loads(self.out.read_text(encoding="utf-8"))["results"]
            self.assertEqual(saved["h002"]["error"], "TimeoutError")
            self.assertEqual(h.run(rows, self.chunks, None, self.out, factory), 0)
            self.assertEqual(h.run(rows, self.chunks, None, self.out, factory), 0)
        self.assertEqual([c.args for c in pipeline.ask.call_args_list],
                         [(rows[i]["question"],) for i in (0, 1, 1)])
        self.assertEqual(factory.call_count, 2)
        rows[0]["question"] = "Changed"
        with self.assertRaisesRegex(ValueError, "Different benchmark"):
            h.run(rows, self.chunks, None, self.out, factory)

    def test_verification_error_is_not_a_correct_abstention(self):
        pipeline = Mock()
        pipeline.ask.return_value = dict(response(), verification_status="error",
                                         verification_error="ValueError", abstained=True)
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(h.run(self.rows[-1:], self.chunks, None,
                                   self.out, lambda _: pipeline), 1)
        self.assertIn("Completed: 0/1 | Errors: 1", log.getvalue())
        self.assertNotIn("Correct abstentions", log.getvalue())
