"""Typed representations of the current FinanceBench source records.

Required identifiers and answer texts must contain non-whitespace characters.
Evidence uses nonnegative page indices and belongs to the question's document.
Nullable fields remain required because the source contains their keys even
when the value is null. Dataset-wide checks are separate from these schemas.
"""
from typing import Annotated, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator


# Reject blank strings without stripping or otherwise changing source text.
NonEmptyString = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]


class FinanceBenchEvidence(BaseModel):
    """One annotated evidence item; evidence_page_num is zero-based."""

    evidence_text: NonEmptyString
    doc_name: NonEmptyString
    evidence_page_num: int = Field(ge=0)
    evidence_text_full_page: str


class FinanceBenchQuestion(BaseModel):
    """One source question, including its reference answer and evidence."""

    financebench_id: NonEmptyString
    company: str
    doc_name: NonEmptyString
    question_type: str
    question_reasoning: str | None
    domain_question_num: str | None
    question: NonEmptyString
    answer: NonEmptyString
    justification: str | None
    dataset_subset_label: str
    evidence: list[FinanceBenchEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def evidence_matches_document(self) -> Self:
        for index, item in enumerate(self.evidence):
            if item.doc_name != self.doc_name:
                raise ValueError(
                    f"evidence[{index}].doc_name must match question.doc_name"
                )
        return self


class FinanceBenchDocument(BaseModel):
    """One document catalogue record; duplicate doc_name values are preserved."""

    doc_name: NonEmptyString
    company: str
    gics_sector: str
    doc_type: str
    doc_period: int
    doc_link: str
