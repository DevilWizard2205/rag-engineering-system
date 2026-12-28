import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.evidence_verifier import EvidenceVerifier, Verification


class VerificationGuardTests(unittest.TestCase):
    def check_one(self, claim, passage, quote=None, *, supported=True):
        judge = Mock()
        judge.generate.return_value = json.dumps({
            "relevant": True,
            "faithful": True,
            "groups": {"C1": {
                "supported": supported,
                "quotes": {"[S1]": passage if quote is None else quote},
            }},
        })
        review = EvidenceVerifier(judge).review(
            "How does this work?", claim + " [S1]",
            [(SimpleNamespace(text=passage), 1.0)], [1]
        )
        judge.generate.assert_called_once()
        return review

    def test_observed_false_positive(self):
        review = self.check_one("Dense retrieval uses numerical embeddings.",
                                "BM25 uses lexical matching.")
        self.assertTrue(review.model.accepted)
        self.assertEqual(review.final, Verification(True, False, False))
        self.assertTrue(review.warnings)

    def test_unrelated_domain(self):
        review = self.check_one("The station provides luggage storage.",
                                "The cafe provides outdoor seating.")
        self.assertFalse(review.final.accepted)

    def test_paraphrase_with_content_overlap(self):
        review = self.check_one("The library lends books for two weeks.",
                                "Library patrons can borrow books for 14 days.")
        self.assertTrue(review.final.accepted)
        self.assertFalse(review.warnings)

    def test_completely_reworded_claim_documents_conservative_rejection(self):
        review = self.check_one("The store shuts at noon.", "Shop closes at midday.")
        self.assertTrue(review.model.accepted)
        self.assertFalse(review.final.accepted)
        self.assertTrue(review.warnings)

    def test_unrelated_excerpt_of_related_passage(self):
        review = self.check_one("Cats are mammals.",
                                "Cats are mammals. Birds have feathers.", "Birds have feathers.")
        self.assertEqual(review.final, Verification(True, True, False))

    def test_generic_only_quote(self):
        review = self.check_one("The database uses vectors.",
                                "The database uses vectors.", "uses")
        self.assertFalse(review.final.citations_correct)

    def test_shared_terms_never_override_negative_judgment(self):
        review = self.check_one("The library is open on Mondays.",
                                "The library is closed on Mondays.", supported=False)
        self.assertFalse(review.model.accepted)
        self.assertFalse(review.final.accepted)

    def test_swapped_passages_with_real_excerpts(self):
        a, b = "Dense retrieval uses embeddings.", "BM25 uses lexical matching."
        judge = Mock()
        judge.generate.return_value = json.dumps({
            "relevant": True, "faithful": True,
            "groups": {
                "C1": {"supported": True, "quotes": {"[S2]": b}},
                "C2": {"supported": True, "quotes": {"[S1]": a}},
            },
        })
        results = [(SimpleNamespace(text=t), 0.1) for t in [a, b]]
        review = EvidenceVerifier(judge).review(
            "Which techniques are used?", f"{a} [S2] {b} [S1]", results, [1, 2]
        )
        self.assertTrue(review.model.accepted)
        self.assertEqual(review.final, Verification(True, True, False))


if __name__ == "__main__":
    unittest.main()
