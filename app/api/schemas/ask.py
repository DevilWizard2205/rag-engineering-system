"""The public question contract excludes internal prompts and retrieval records."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, UUID4, model_validator

from app.generation.citations import CitationExtractor


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    query: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000),
    ] = Field(examples=["What is hybrid retrieval?"])


class OutputModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Citation(OutputModel):
    number: int = Field(
        ge=1, description="Original source number in the answer, e.g. 3 for [S3]."
    )
    chunk_id: str = Field(min_length=1)
    score: float = Field(description="Raw reranker score. Negative values are possible.")


class VerificationChecks(OutputModel):
    relevant: bool | None
    faithful: bool | None
    citations_correct: bool


AbstentionReason = Literal[
    "no_evidence", "model_abstained", "missing_citations", "invalid_citations",
    "invalid_citation_placement", "irrelevant_answer", "unsupported_answer",
    "incorrect_attribution", "low_confidence",
]
Score = Annotated[float, Field(ge=0, le=1)]


class AskResponse(OutputModel):
    trace_id: UUID4
    latency_ms: float = Field(ge=0, description="Time spent running the RAG pipeline.")
    abstained: bool
    abstention_reason: AbstentionReason | None = None
    answer: str | None = Field(min_length=1, description="Null when the pipeline abstains.")
    citations: list[Citation]
    retrieval_confidence: Score = Field(
        description="Heuristic based on the highest reranker score."
    )
    confidence: Score | None = Field(
        description="Heuristic composite score for the answer. Null on abstention."
    )
    verification_status: Literal["supported", "insufficient", "not_run"]
    verification_checks: VerificationChecks | None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        checks = self.verification_checks
        if self.verification_status == "not_run":
            if checks is not None:
                raise ValueError("Skipped verification cannot have checks")
        else:
            if checks is None:
                raise ValueError("Verification requires checks")
            passed = (
                checks.relevant is True
                and checks.faithful is True
                and checks.citations_correct
            )
            if passed != (self.verification_status == "supported"):
                raise ValueError("Verification status disagrees with checks")
            if passed == self.abstained:
                raise ValueError("Verification disagrees with the decision")

        if self.abstained:
            if (
                not self.abstention_reason or self.answer is not None
                or self.citations or self.confidence is not None
            ):
                raise ValueError("An abstention must have a reason and no draft content")
        else:
            if (
                self.abstention_reason is not None or not self.answer
                or self.confidence is None
            ):
                raise ValueError("A returned answer requires content and a score")
            markers = CitationExtractor().extract(self.answer)
            if not markers or markers != [citation.number for citation in self.citations]:
                raise ValueError("Citations must match the final answer's unique source numbers")
        return self


class ErrorResponse(OutputModel):
    detail: str
