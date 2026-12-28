from dataclasses import asdict

from app.generation.citation_repair import REPAIRABLE, propose
from app.generation.context import ContextBuilder
from app.generation.prompt import PromptBuilder
from app.generation.citations import CitationExtractor
from app.generation.citation_validator import CitationValidator
from app.generation.coverage import CitationCoverage
from app.generation.confidence import ConfidenceCalculator
from app.generation.abstention import AbstentionChecker


class RAGPipeline:

    def __init__(
        self,
        retriever,
        llm,
        retrieval_top_k: int = 10,
        final_top_k: int = 5,
        confidence_threshold: float = 0.5,
        evidence_verifier=None,
        *,
        citation_repair: bool = False,
    ):
        self.retriever = retriever
        self.llm = llm
        self.evidence_verifier = evidence_verifier
        if citation_repair and evidence_verifier is None:
            raise ValueError("Citation repair requires an evidence verifier.")
        self.citation_repair = citation_repair

        self.retrieval_top_k = retrieval_top_k
        self.final_top_k = final_top_k

        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()

        self.citation_extractor = CitationExtractor()
        self.citation_validator = CitationValidator()
        self.coverage_calculator = CitationCoverage()

        self.confidence_calculator = ConfidenceCalculator()

        self.abstention_checker = AbstentionChecker(
            threshold=confidence_threshold
        )

    def ask(self, query: str):

        # 1. Retrieve and rerank
        results = self.retriever.search(
            query=query,
            retrieval_top_k=self.retrieval_top_k,
            final_top_k=self.final_top_k,
        )

        # 2. Build context
        context = self.context_builder.build(results)

        # 3. Build prompt
        prompt = self.prompt_builder.build(
            query=query,
            context=context,
        )

        # 4. Generate answer
        raw_answer = self.llm.generate(prompt)
        initial = self._assess(query, raw_answer, results)
        final = initial
        diagnostics = {}
        if self.citation_repair and initial["abstention_reason"] in REPAIRABLE:
            # One attempt with the original evidence, never another retrieval.
            repair = {"initial": initial, "candidate": None, "status": "declined"}
            diagnostics["repair"] = repair
            try:
                candidate = propose(self.llm, query, raw_answer, results)
            except Exception as exc:
                # Keep technical failures distinguishable from content refusals.
                repair["status"] = "error"
                final = {
                    **initial,
                    "answer": "Unable to verify the answer at the moment.",
                    "abstention_reason": "repair_error",
                    "verification_status": "error",
                    "verification_error": type(exc).__name__,
                    "verification_checks": None,
                }
            else:
                if candidate is not None:
                    repair["candidate"] = candidate
                    final = self._assess(query, candidate, results)
                    if final["verification_status"] == "error":
                        repair["status"] = "error"
                    else:
                        repair["status"] = "rejected" if final["abstained"] else "accepted"

        return {
            "query": query,
            "raw_answer": raw_answer,
            "results": results,
            "context": context,
            "prompt": prompt,
            **final,
            **diagnostics,
        }

    def _assess(self, query, raw_answer, results):
        """Run the same validation, scoring and verifier on either draft."""
        answer = raw_answer

        # 5. Extract citations
        citations = self.citation_extractor.extract(answer)

        # 6. Validate citations
        citation_validation = (
            self.citation_validator.validate(
                citations=citations,
                number_of_sources=len(results),
            )
        )

        # 7. Calculate citation coverage
        citation_coverage = (
            self.coverage_calculator.calculate(
                citations=citations,
                number_of_sources=len(results),
            )
        )

        # 8. Retrieval confidence
        retrieval_confidence = (
            self.confidence_calculator
            .retrieval_confidence(results)
        )

        # 9. Composite confidence
        composite_confidence = (
            self.confidence_calculator
            .composite_confidence(
                retrieval_confidence=retrieval_confidence,
                citation_valid=citation_validation["all_valid"],
                citation_coverage=citation_coverage,
            )
        )

        # 10. Evidence verification
        verification_status = "not_run"
        verification_error = None
        verification_checks = None
        abstention_reason = None

        if not results:
            abstention_reason = "no_evidence"

        elif raw_answer.strip().casefold() == (
            self.abstention_checker.get_message().casefold()
        ):
            abstention_reason = "model_abstained"

        elif not citations:
            abstention_reason = "missing_citations"

        elif not citation_validation["all_valid"]:
            abstention_reason = "invalid_citations"

        elif self.evidence_verifier is not None:

            try:
                decision = self.evidence_verifier.evaluate(
                    query=query,
                    answer=raw_answer,
                    results=results,
                    citations=citations,
                )

                verification_checks = asdict(decision)
                if decision.accepted:
                    verification_status = "supported"
                else:
                    verification_status = "insufficient"
                    if decision.relevant is None:
                        abstention_reason = "invalid_citation_placement"
                    elif not decision.relevant:
                        abstention_reason = "irrelevant_answer"
                    elif not decision.faithful:
                        abstention_reason = "unsupported_answer"
                    else:
                        abstention_reason = "incorrect_attribution"

            except Exception as error:
                verification_status = "error"
                verification_error = type(error).__name__
                abstention_reason = "verification_error"

        elif self.abstention_checker.should_abstain(
            composite_confidence
        ):
            abstention_reason = "low_confidence"

        # 11. Final abstention decision
        should_abstain = abstention_reason is not None

        if should_abstain:
            if abstention_reason == "verification_error":
                answer = "Unable to verify the answer at the moment."
            else:
                answer = self.abstention_checker.get_message()

        # 12. Return response and diagnostic information
        return {
            "answer": answer,
            "citations": citations,
            "citation_validation": citation_validation,
            "citation_coverage": citation_coverage,
            "retrieval_confidence": retrieval_confidence,
            "confidence": composite_confidence,
            "verification_status": verification_status,
            "verification_checks": verification_checks,
            "verification_error": verification_error,
            "abstention_reason": abstention_reason,
            "abstained": should_abstain,
        }