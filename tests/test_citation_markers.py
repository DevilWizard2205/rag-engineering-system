import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.citation_validator import CitationValidator
from app.generation.citations import CitationExtractor
from app.generation.context import ContextBuilder
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline
from app.generation.prompt import PromptBuilder


class CitationMarkerTests(unittest.TestCase):
    def setUp(self):
        self.results = [
            (SimpleNamespace(text="Citation validation checks references. Example: [7]."), 1.0),
            (SimpleNamespace(text="A second passage."), 0.6),
        ]
        self.extract = CitationExtractor().extract

    def test_context_preserves_literal_examples(self):
        text = ContextBuilder().build(self.results)
        self.assertEqual(text, "[S1]\nCitation validation checks references. Example: [7].\n\n[S2]\nA second passage.")
        self.assertEqual(ContextBuilder().build([]), "")

    def test_only_source_markers_count(self):
        self.assertEqual(self.extract("For example, [7] is invalid. [S1]"), [1])
        self.assertEqual(self.extract("The only number is [7]."), [])
        self.assertEqual(self.extract("[S12][S2][S12]"), [2, 12])

    def test_out_of_range_still_rejected(self):
        ids = self.extract("Claim [S1][S0][S99]")
        validation = CitationValidator().validate(citations=ids, number_of_sources=2)
        self.assertEqual(validation["invalid_citations"], [0, 99])
        self.assertFalse(validation["all_valid"])

    def test_prompt_uses_source_markers(self):
        prompt = PromptBuilder().build(query="What is validation?", context="sample")
        self.assertIn("[S1]", prompt)

    def test_verifier_keeps_source_number(self):
        judge = Mock()
        judge.generate.return_value = (
            '{"relevant":true,"faithful":true,"groups":{"C1":'
            '{"supported":true,"quotes":{"[S2]":"A second passage."}}}}'
        )
        self.assertTrue(EvidenceVerifier(judge).verify(
            "What is next?", "A second passage. [S2]", self.results, [2]
        ))
        prompt = judge.generate.call_args.args[0]
        payload = json.loads(prompt.split("Input JSON:\n", 1)[1])
        self.assertEqual(payload["groups"]["C1"]["sources"], {"[S2]": "A second passage."})
        self.assertNotIn(self.results[0][0].text, prompt)

    def test_pipeline_with_example_and_source(self):
        retriever, llm, judge = Mock(), Mock(), Mock()
        retriever.search.return_value = self.results
        llm.generate.return_value = "Validation checks references. For example, [7] is invalid. [S1]"
        judge.generate.return_value = (
            '{"relevant":true,"faithful":true,"groups":{"C1":'
            '{"supported":true,"quotes":{"[S1]":"Citation validation checks references."}}}}'
        )
        pipeline = RAGPipeline(retriever=retriever, llm=llm, evidence_verifier=EvidenceVerifier(judge))
        result = pipeline.ask("What is citation validation?")
        self.assertEqual(result["citations"], [1])
        self.assertFalse(result["abstained"])
        self.assertEqual(result["answer"], llm.generate.return_value)

    def test_pipeline_rejects_missing_or_invented_sources(self):
        retriever, llm, verifier = Mock(), Mock(), Mock()
        retriever.search.return_value = self.results
        pipeline = RAGPipeline(retriever=retriever, llm=llm, evidence_verifier=verifier)
        for output, reason in [("Example [7]", "missing_citations"),
                               ("Claim [S1][S99]", "invalid_citations")]:
            with self.subTest(output=output):
                llm.generate.return_value = output
                result = pipeline.ask("What is citation validation?")
                self.assertTrue(result["abstained"])
                self.assertEqual(result["abstention_reason"], reason)
        verifier.evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
