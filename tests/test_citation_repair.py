import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.citation_repair import propose
from app.generation.evidence_verifier import EvidenceVerifier
from app.generation.pipeline import RAGPipeline


A = "Cedar opens at noon."
B = "Maple closes at six."


def verdict(*sources, relevant=True, faithful=True, supported=True):
    groups = {}
    for i, refs in enumerate(sources, 1):
        groups[f"C{i}"] = {
            "supported": supported,
            "quotes": {f"[S{n}]": quote for n, quote in refs.items()},
        }
    return json.dumps(dict(relevant=relevant, faithful=faithful, groups=groups))


class CitationRepairTests(unittest.TestCase):
    def setUp(self):
        self.search = Mock()
        self.search.search.return_value = [(SimpleNamespace(text=t), 1.0) for t in (A, B)]
        self.model = Mock()
        self.judge = Mock()
        self.pipeline = RAGPipeline(
            self.search, self.model, evidence_verifier=EvidenceVerifier(self.judge),
            citation_repair=True,
        )

    def ask(self, raw, plan="[[1]]", *verdicts):
        self.model.generate.side_effect = [raw, plan]
        self.judge.generate.side_effect = list(verdicts)
        return self.pipeline.ask("What are the hours?")

    def test_missing_repaired_and_rescored(self):
        row = self.ask(A, "[[1]]", verdict({1: A}))
        self.assertEqual(row["raw_answer"], A)
        self.assertEqual(row["answer"], A + " [S1]")
        self.assertEqual(row["repair"]["status"], "accepted")
        self.assertEqual(row["repair"]["initial"]["abstention_reason"], "missing_citations")
        self.assertEqual(row["repair"]["initial"]["citations"], [])
        self.assertEqual(row["citations"], [1])
        self.assertEqual(row["citation_coverage"], 0.5)
        self.assertGreater(row["confidence"], row["repair"]["initial"]["confidence"])
        self.assertFalse(row["abstained"])
        self.search.search.assert_called_once()
        self.judge.generate.assert_called_once()
        self.assertEqual(self.model.generate.call_count, 2)
        prompt = self.model.generate.call_args.args[0]
        self.assertEqual(json.loads(prompt.split("Input JSON:\n")[1])["sources"],
                         {"1": A, "2": B})

    def test_trailing_uncited_sentence(self):
        raw = "Cedar opens at noon [S1]. " + B
        row = self.ask(raw, "[[1],[2]]", verdict({1: A}, {2: B}))
        self.assertEqual(row["answer"], A + " [S1] " + B + " [S2]")
        self.assertEqual(row["repair"]["initial"]["abstention_reason"],
                         "invalid_citation_placement")
        self.judge.generate.assert_called_once()

    def test_swapped_sources_checked_again(self):
        row = self.ask(A + " [S2] " + B + " [S1]", "[[1],[2]]",
                       verdict({2: None}, {1: None}), verdict({1: A}, {2: B}))
        self.assertEqual(row["repair"]["initial"]["abstention_reason"], "incorrect_attribution")
        self.assertEqual(row["answer"], A + " [S1] " + B + " [S2]")
        self.assertEqual(self.judge.generate.call_count, 2)
        self.assertEqual(self.model.generate.call_count, 2)
        self.search.search.assert_called_once()

    def test_plain_brackets_decimals_and_negation_preserved(self):
        self.model.generate.return_value = "[[2]]"
        text = "Trial [7] did not exceed 3.14 units."
        result = propose(self.model, "Which trial?", text, self.search.search.return_value)
        self.assertEqual(result, text + " [S2]")

    def test_unsupported_repair_fails_closed(self):
        raw = "Cedar opens at midnight."
        row = self.ask(raw, "[[1]]", verdict({1: None}, faithful=False, supported=False))
        self.assertEqual(row["repair"]["status"], "rejected")
        self.assertEqual(row["abstention_reason"], "unsupported_answer")
        self.assertTrue(row["abstained"])
        self.assertNotIn("midnight", row["answer"])

    def test_repeated_attribution_failure_cannot_loop(self):
        row = self.ask(A + " [S1][S2]", "[[1]]",
                       verdict({1: A, 2: None}), verdict({1: None}))
        self.assertTrue(row["abstained"])
        self.assertEqual(row["repair"]["status"], "rejected")
        self.assertEqual(self.model.generate.call_count, 2)
        self.assertEqual(self.judge.generate.call_count, 2)

    def test_malformed_plans_and_technical_failures(self):
        for plan in ("Rewritten claim [S1]", "{}", "[[0]]", "[[-1]]", "[[3]]",
                     "[[true]]", '[[1,"2"]]', "[null]", "[[1,1]]", "[[1],[2]]",
                     TimeoutError("private")):
            with self.subTest(plan=plan):
                row = self.ask(A, plan)
                self.assertTrue(row["abstained"])
                self.assertEqual(row["raw_answer"], A)
                self.assertEqual(row["verification_status"], "error")
                self.assertEqual(row["abstention_reason"], "repair_error")
                self.assertNotIn("private", str(row))
        self.judge.generate.assert_not_called()

    def test_verifier_failure_during_retry(self):
        row = self.ask(A, "[[1]]", "invalid verdict")
        self.assertEqual(row["abstention_reason"], "verification_error")
        self.assertEqual(row["repair"]["status"], "error")
        self.assertTrue(row["abstained"])

    def test_declined_no_extra_verification(self):
        row = self.ask(A, "[]")
        self.assertEqual(row["repair"]["status"], "declined")
        self.assertTrue(row["abstained"])
        self.judge.generate.assert_not_called()

    def test_empty_source_list_declines_whole_answer(self):
        for draft, plan in [(A, "[[]]"), (A + " " + B, "[[1],[]]"),
                            (A + " " + B, "[[],[2]]"), (A + " " + B, "[[],[]]")]:
            with self.subTest(plan=plan):
                row = self.ask(draft, plan)
                self.assertTrue(row["abstained"])
                self.assertEqual(row["repair"]["status"], "declined")
                self.assertIsNone(row["repair"]["candidate"])
                self.assertIsNone(row["verification_error"])
                self.assertEqual(row["raw_answer"], draft)
        self.judge.generate.assert_not_called()

    def test_all_empty_wrong_count_declines_with_warning(self):
        for draft, plan in [(A, "[[],[]]"), (A + " " + B, "[[]]"), (B, "[[],[],[]]")]:
            with self.subTest(plan=plan):
                with self.assertLogs("app.generation.citation_repair", "WARNING") as log:
                    row = self.ask(draft, plan)
                self.assertIn("empty source lists", log.output[0])
                self.assertTrue(row["abstained"])
                self.assertEqual(row["repair"]["status"], "declined")
                self.assertIsNone(row["verification_error"])
                self.assertIsNone(row["repair"]["candidate"])
                self.assertEqual(row["answer"], self.pipeline.abstention_checker.get_message())
        self.judge.generate.assert_not_called()

    def test_wrong_count_with_nonempty_or_invalid_entries_still_errors(self):
        for plan in ("[[],[1]]", "[[1],[]]", "[[],null]", "[[],false]",
                     "[[],0]", "[[],{}]", "[[],[[]]]", "null", "{}"):
            with self.subTest(plan=plan):
                row = self.ask(A, plan)
                self.assertTrue(row["abstained"])
                self.assertEqual(row["verification_error"], "RepairFormatError")
        self.judge.generate.assert_not_called()

    def test_empty_slot_does_not_hide_broken_response(self):
        for plan in ("[[1]]", "[[],[3]]", "[[0],[]]", "[[],false]", "[[],[1,1]]"):
            with self.subTest(plan=plan):
                row = self.ask(A + " " + B, plan)
                self.assertTrue(row["abstained"])
                self.assertEqual(row["verification_error"], "RepairFormatError")
        self.judge.generate.assert_not_called()

    def test_focused_live_script_can_distinguish_invalid_json(self):
        import io
        from contextlib import redirect_stdout
        from scripts.check_citation_repair import check

        for plan, status in (("[[]]", 0), ("[]", 0), ("no support", 1)):
            with self.subTest(plan=plan):
                self.model.reset_mock()
                self.model.generate.return_value = plan
                with redirect_stdout(io.StringIO()) as log:
                    result = check(self.model, unsupported_only=True)
                self.model.generate.assert_called_once()
                self.assertEqual(result, status)
                self.assertIn("Source selection: " + repr(plan), log.getvalue())
                self.assertIn("Passed: " + str(1-status) + "/1", log.getvalue())

    def test_no_retry_for_other_decisions(self):
        for raw, decision, reason in (
            (A + " [S1]", verdict({1: A}), None),
            (A + " [S1]", verdict({1: A}, faithful=False), "unsupported_answer"),
            (A + " [S1]", verdict({1: A}, relevant=False), "irrelevant_answer"),
            (A + " [S1]", "bad", "verification_error"),
            (A + " [S99]", "", "invalid_citations"),
            (self.pipeline.abstention_checker.get_message(), "", "model_abstained"),
        ):
            with self.subTest(reason=reason):
                self.model.reset_mock()
                row = self.ask(raw, "[[1]]", decision)
                self.assertEqual(row["abstention_reason"], reason)
                self.assertNotIn("repair", row)
                self.model.generate.assert_called_once()

    def test_no_evidence(self):
        self.search.search.return_value = []
        row = self.ask(A)
        self.assertEqual(row["abstention_reason"], "no_evidence")
        self.model.generate.assert_called_once()

    def test_disabled_by_default_and_requires_verifier(self):
        with self.assertRaises(ValueError):
            RAGPipeline(self.search, self.model, citation_repair=True)
        pipeline = RAGPipeline(self.search, self.model, evidence_verifier=EvidenceVerifier(self.judge))
        self.model.generate.return_value = A
        row = pipeline.ask("When?")
        self.assertEqual(row["abstention_reason"], "missing_citations")
        self.assertNotIn("repair", row)
        self.model.generate.assert_called_once()

    def test_refuse_embedded_markers_in_numbers(self):
        for text in ("Cost 1[S1]0 dollars", "Cost 1[S1].5 dollars"):
            self.assertIsNone(propose(self.model, "Price?", text, self.search.search.return_value))
        self.model.generate.assert_not_called()

    def test_development_script_with_stubbed_live_responses(self):
        import io
        from contextlib import redirect_stdout
        from scripts.check_citation_repair import FIRST, SECOND, check

        self.model.generate.side_effect = [
            "[[1]]", verdict({1: FIRST}),
            "[[1],[2]]", verdict({1: FIRST}, {2: SECOND}),
            verdict({1: FIRST, 2: None}), "[[1]]", verdict({1: FIRST}),
            "[]",
        ]
        with redirect_stdout(io.StringIO()) as captured:
            self.assertEqual(check(self.model), 0, captured.getvalue())
        self.assertIn("Passed: 4/4", captured.getvalue())
