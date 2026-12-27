"""Structured outputs exchanged between the model and the graph."""

from typing import Literal

from pydantic import BaseModel, Field


class Intake(BaseModel):
    in_scope: bool = Field(description="True only for due diligence on one company as a supplier or partner")
    refusal_reason: str = Field(description="One sentence if out of scope, otherwise empty")
    company_query: str = Field(description="Company name or SIREN exactly as the user gave it, else empty")
    language: Literal["en", "fr"] = Field(description="Language the user wrote in")
    focus: str = Field(description="Specific concern the user raised, or empty")


class Claim(BaseModel):
    text: str = Field(description="One factual sentence")
    evidence_ids: list[str] = Field(description="evidence_id values of the tool results that state this fact")


class Section(BaseModel):
    title: str
    claims: list[Claim]


class Memo(BaseModel):
    recommendation: Literal["proceed", "proceed_with_conditions", "escalate"]
    rationale: Claim
    sections: list[Section]
    open_questions: list[str] = Field(description="What the sources could not establish")

    def claims(self) -> list[Claim]:
        return [self.rationale, *(c for s in self.sections for c in s.claims)]
