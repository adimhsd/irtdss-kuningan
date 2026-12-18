"""Pydantic v2 schemas and standard API error helpers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RagRoute = Literal["analytic_mcdm", "policy_rag", "hybrid_analytic_policy", "out_of_scope"]
CitationStatus = Literal[
    "CITATIONS_VALID",
    "CITATIONS_PARTIAL",
    "CITATIONS_MISSING",
    "CITATIONS_HALLUCINATED",
    "NOT_APPLICABLE",
]
RelevanceStatus = Literal[
    "RELEVANT",
    "PARTIALLY_RELEVANT",
    "LOW_RELEVANCE",
    "INSUFFICIENT_EVIDENCE",
]


class ApiError(Exception):
    """Consistent structured error translated to JSON {error: {code, message, detail}}."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        detail: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail or {}
        self.headers = dict(headers) if headers else None


class WhatIfOverride(BaseModel):
    destination_id: str = Field(..., min_length=3)
    criteria: dict[str, float] = Field(..., min_length=1)


class McdmSimulateRequest(BaseModel):
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    overrides: list[WhatIfOverride] = Field(..., min_length=1)


class ScenarioCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    description: str = Field("", max_length=1000)
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    overrides: list[WhatIfOverride] = Field(..., min_length=1)


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    destination_id: str | None = None
    mode: Literal["strict_retrieval", "slm_synthesis"] = "strict_retrieval"
    provider: Literal["ollama", "openai"] | None = None
    model: str | None = None
    retrieval_mode: Literal["hybrid", "hybrid_rerank", "bm25", "dense"] = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=10)


class SnapshotCreateRequest(BaseModel):
    label: str = Field(..., min_length=2, max_length=160)
    period_tag: str = Field(..., min_length=2, max_length=60)
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    notes: str = Field("", max_length=1000)
    include_kunreview: bool = True


class KunReviewSubmissionRequest(BaseModel):
    destination_id: str = Field(..., min_length=3)
    rating_1_5: int = Field(..., ge=1, le=5)
    review_text: str = Field(..., min_length=10, max_length=4000)
    visit_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    aspect_labels: str = Field("", max_length=300)
    sentiment_label: Literal["positive", "neutral", "negative"] | None = None
    consent_confirmed: bool

    @field_validator("review_text")
    @classmethod
    def check_review_text_non_blank(cls, val: str) -> str:
        cleaned = val.strip()
        if len(cleaned) < 10:
            raise ValueError("Teks ulasan minimal 10 karakter.")
        return cleaned


class BenchmarkRunRequest(BaseModel):
    run_name: str = Field("Kuningan SLM Eval", min_length=2, max_length=160)
    models: list[str] = Field(
        default_factory=lambda: ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b"],
        min_length=1,
    )
    retrieval_modes: list[Literal["hybrid", "hybrid_rerank", "bm25", "dense"]] = Field(
        default_factory=lambda: ["hybrid", "hybrid_rerank"],
        min_length=1,
    )
    smoke_limit: int = Field(0, ge=0, le=28)


class IndexBuildRequest(BaseModel):
    filenames: list[str] | None = None
    force: bool = False


class IndexSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    filename: str | None = None
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    include_policy_corpus: bool = False
