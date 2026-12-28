import json
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.evidence_verifier import EvidenceVerifier, VerificationFormatError
from app.generation.pipeline import RAGPipeline


def verdict(relevant=True, faithful=True, citations_correct=True):
    return json.dumps({
        "relevant": relevant,
        "faithful": faithful,
        "groups": {"C1": {
            "supported": citations_correct,
            "quotes": {"[S1]": "avoid repeat work" if citations_correct else None},
        }},
    })


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.judge = Mock()
        self.verifier = EvidenceVerifier(self.judge)
        self.retriever = Mock()
        self.retriever.search.return_value = [
            (SimpleNamespace(text="Store embeddings once to avoid repeat work."), -1.2)
        ]
        self.query = "Why store embeddings?"
        self.llm.generate.return_value = "To avoid repeated computation. [S1]"

    def ask(self):
        pipeline = RAGPipeline(self.retriever, self.llm, evidence_verifier=self.verifier)
        return pipeline.ask(self.query)

    def test_all_eight_combinations_and_one_call(self):
        for relevant, faithful, correct in product((True, False), repeat=3):
            checks = dict(relevant=relevant, faithful=faithful, citations_correct=correct)
            with self.subTest(checks=checks):
                self.judge.reset_mock()
                self.judge.generate.return_value = verdict(**checks)
                result = self.ask()
                self.judge.generate.assert_called_once()
                self.assertEqual(result["verification_checks"], checks)
                self.assertEqual(result["abstained"], not all(checks.values()))
                self.assertEqual(result["raw_answer"], self.llm.generate.return_value)
                if result["abstained"]:
                    self.assertNotEqual(result["answer"], result["raw_answer"])
                else:
                    self.assertEqual(result["answer"], result["raw_answer"])

    def test_failure_reasons(self):
        for field, reason in [
            ("relevant", "irrelevant_answer"),
            ("faithful", "unsupported_answer"),
            ("citations_correct", "incorrect_attribution"),
        ]:
            with self.subTest(field=field):
                checks = dict(relevant=True, faithful=True, citations_correct=True)
                checks[field] = False
                self.judge.generate.return_value = verdict(**checks)
                self.assertEqual(self.ask()["abstention_reason"], reason)

    def test_invalid_verdict_is_a_technical_failure(self):
        for response in [
            "", "SUPPORTED", "false", "[]", "{}", '{"relevant": true}',
            verdict(relevant=1), verdict(relevant="false"), verdict(faithful=None),
            verdict().replace('"C1"', '"C2"'), verdict().replace('[S1]', '[S2]'),
            verdict().replace('"avoid repeat work"', '42'),
            verdict().replace('"supported": true', '"supported": 1'),
            verdict().replace('"relevant":', '"relevant": false, "relevant":'),
            verdict().replace('"relevant":', '"extra": false, "relevant":'),
        ]:
            with self.subTest(response=response):
                self.judge.generate.return_value = response
                result = self.ask()
                self.assertTrue(result["abstained"])
                self.assertEqual(result["verification_status"], "error")
                self.assertEqual(result["verification_error"], VerificationFormatError.__name__)
                self.assertIsNone(result["verification_checks"])
                self.assertEqual(result["abstention_reason"], "verification_error")

    def test_verify_remains_boolean(self):
        for relevant in (True, False):
            self.judge.generate.return_value = verdict(relevant=relevant)
            supported = self.verifier.verify(
                self.query, self.llm.generate.return_value, self.retriever.search.return_value, [1]
            )
            self.assertIs(supported, relevant)

    def test_invalid_or_mismatched_references_skip_judge(self):
        for answer, ids in [
            ("No source.", []), ("", [1]), ("Example [7]", [1]),
            ("Claim [S1][S9]", [1]), ("Claim [S0]", [0]), ("Claim [S2]", [2]),
        ]:
            with self.subTest(answer=answer):
                self.assertFalse(self.verifier.verify(
                    self.query, answer, self.retriever.search.return_value, ids
                ))
        self.judge.generate.assert_not_called()

    def test_explicit_abstention_skips_verification(self):
        self.llm.generate.return_value = (
            "I don't have enough information in the provided documents to answer this question."
        )
        result = self.ask()
        self.assertEqual(result["abstention_reason"], "model_abstained")
        self.assertIsNone(result["verification_checks"])
        self.judge.generate.assert_not_called()

    def test_legacy_mode_without_verifier(self):
        result = RAGPipeline(self.retriever, self.llm, confidence_threshold=0.9).ask(self.query)
        self.assertEqual(result["abstention_reason"], "low_confidence")
        self.assertIsNone(result["verification_checks"])


if __name__ == "__main__":
    unittest.main()
