from typing import Literal

from pydantic import BaseModel, Field


class QueryExpansion(BaseModel):
    queries: list[str] = Field(min_length=3, max_length=8)


class ResearchPlan(BaseModel):
    question: str

    sub_questions: list[str] = Field(
        min_length=1,
        max_length=8,
    )

    search_queries: list[str] = Field(
        min_length=1,
        max_length=12,
    )

    required_evidence: list[str] = Field(
        min_length=1,
        max_length=10,
    )

    source_types: list[str]

    temporal_requirement: str = "none"

    stopping_criteria: list[str]


class SourceMetadata(BaseModel):
    source_id: str
    title: str
    source_type: str

    url: str | None = None
    year: int | None = None

    authors: list[str] = Field(default_factory=list)

    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None

    page: int | None = None
    section: str | None = None

    quality_score: float = 0.0


class Evidence(BaseModel):
    evidence_id: str

    source_id: str
    text: str

    relevance_score: float = 0.0
    retrieval_score: float = 0.0
    rerank_score: float = 0.0

    supports: list[str] = Field(default_factory=list)
    contradicts: list[str] = Field(default_factory=list)


class ResearchClaim(BaseModel):
    claim_id: str
    claim: str

    evidence_ids: list[str] = Field(default_factory=list)

    confidence: float = 0.0

    status: Literal[
        "supported",
        "partially_supported",
        "unsupported",
        "contradicted",
    ] = "unsupported"


class ResearchReport(BaseModel):
    answer: str

    claims: list[ResearchClaim]

    citations: list[str]

    limitations: list[str]

    evidence_sufficient: bool

    confidence: float
