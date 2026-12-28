import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.evidence_verifier import EvidenceVerifier, VerificationFormatError
from app.generation.pipeline import RAGPipeline


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.question = "What do the two retrievers use?"
        self.dense = "Dense retrieval uses embeddings."
        self.bm25 = "BM25 uses lexical matching."
        self.results = [(SimpleNamespace(text=t), 1.0) for t in (self.dense, self.bm25)]
        self.judge = Mock()
        self.verifier = EvidenceVerifier(self.judge)
        self.answer = "Dense retrieval uses embeddings [S1]. BM25 uses lexical matching [S2]."

    def evaluate(self, groups, answer=None, ids=None):
        self.judge.generate.return_value = json.dumps({
            "relevant": True, "faithful": True, "groups": groups
        })
        return self.verifier.evaluate(
            self.question, answer or self.answer, self.results, ids or [1, 2]
        )

    @staticmethod
    def row(quotes, supported=True):
        return {"quotes": quotes, "supported": supported}

    def payload(self):
        self.judge.generate.assert_called_once()
        prompt = self.judge.generate.call_args.args[0]
        return json.loads(prompt.split("Input JSON:\n", 1)[1])

    def test_matched_sources(self):
        verdict = self.evaluate({
            "C1": self.row({"[S1]": self.dense}),
            "C2": self.row({"[S2]": self.bm25}),
        })
        self.assertTrue(verdict.accepted)
        self.judge.generate.assert_called_once()

    def test_borrowed_quotes_fail_even_when_judge_says_supported(self):
        verdict = self.evaluate({
            "C1": self.row({"[S2]": self.dense}),
            "C2": self.row({"[S1]": self.bm25}),
        }, "Dense retrieval uses embeddings [S2]. BM25 uses lexical matching [S1].")
        self.assertEqual((verdict.relevant, verdict.faithful, verdict.citations_correct),
                         (True, True, False))
        self.assertFalse(verdict.accepted)
        groups = self.payload()["groups"]
        self.assertEqual(groups["C1"]["sources"], {"[S2]": self.bm25})
        self.assertEqual(groups["C2"]["sources"], {"[S1]": self.dense})
        self.assertEqual(groups["C2"]["claim"], "BM25 uses lexical matching")

    def test_no_support_or_no_quote_rejects(self):
        for quote, supported in [(None, True), ("", True), ("unsupported", True),
                                 (self.dense, False)]:
            with self.subTest(quote=quote, supported=supported):
                verdict = self.evaluate({"C1": self.row({"[S1]": quote}, supported)},
                                        self.dense + " [S1]", [1])
                self.assertFalse(verdict.accepted)

    def test_adjacent_markers_form_one_group(self):
        verdict = self.evaluate({
            "C1": self.row({"[S1]": self.dense, "[S2]": "BM25 uses   lexical matching."}),
        }, "The methods use embeddings and lexical matching [S1] [S2].")
        self.assertTrue(verdict.accepted)
        self.assertEqual(len(self.payload()["groups"]), 1)

    def test_group_requires_every_attached_source(self):
        verdict = self.evaluate({
            "C1": self.row({"[S1]": self.dense, "[S2]": None}),
        }, self.dense + " [S1][S2]")
        self.assertFalse(verdict.accepted)

    def test_reused_marker_has_distinct_checks(self):
        verdict = self.evaluate({
            "C1": self.row({"[S1]": self.dense}),
            "C2": self.row({"[S1]": None}, False),
        }, self.dense + " [S1] " + self.bm25 + " [S1]", [1])
        self.assertFalse(verdict.accepted)
        self.assertEqual(len(self.payload()["groups"]), 2)

    def test_missing_group_is_format_error(self):
        with self.assertRaises(VerificationFormatError):
            self.evaluate({"C1": self.row({"[S1]": self.dense})})

    def test_uncited_tail_is_rejected_locally(self):
        retriever, generator = Mock(), Mock()
        retriever.search.return_value = self.results
        generator.generate.return_value = "Dense retrieval uses embeddings [S1]. BM25 never fails."
        pipeline = RAGPipeline(retriever, generator, evidence_verifier=self.verifier)
        result = pipeline.ask(self.question)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["abstention_reason"], "invalid_citation_placement")
        self.assertIsNone(result["verification_checks"]["relevant"])
        self.judge.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
