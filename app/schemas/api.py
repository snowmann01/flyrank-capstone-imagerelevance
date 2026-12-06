from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ImageIngestItem(BaseModel):
    """Single image registration payload."""

    filename: str = Field(..., min_length=1, max_length=255)
    storage_path: str = Field(..., min_length=1, max_length=512)
    license_info: Optional[str] = Field(default=None, max_length=255)
    source_hint: Optional[str] = Field(default=None, max_length=255)

    @field_validator("filename", "storage_path")
    @classmethod
    def no_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Value must not be blank")
        return cleaned


class ImageIngestRequest(BaseModel):
    """Batch image registration payload."""

    images: List[ImageIngestItem] = Field(..., min_length=1, max_length=200)


class ImageTagOut(BaseModel):
    subject: str
    category: str
    attributes: List[str]
    caption: str
    confidence: float
    model_name: str
    flagged_low_confidence: bool


class ImageOut(BaseModel):
    id: int
    tenant_id: str
    filename: str
    storage_path: str
    content_sha256: str
    status: str
    failure_reason: Optional[str] = None
    tag: Optional[ImageTagOut] = None
    created_at: datetime


class BatchJobCreateRequest(BaseModel):
    idempotency_key: str = Field(..., min_length=3, max_length=128)
    image_ids: Optional[List[int]] = Field(default=None, description="Optional subset of image IDs; defaults to all pending/failed")
    reprocess_all: bool = Field(default=False)


class BatchJobOut(BaseModel):
    id: int
    tenant_id: str
    idempotency_key: str
    job_type: str
    status: str
    total_items: int
    processed_items: int
    flagged_items: int
    failed_items: int
    retries_total: int
    alert_triggered: bool
    error_summary: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class PostCreateRequest(BaseModel):
    external_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=3, max_length=300)
    body: str = Field(..., min_length=10, max_length=20000)
    expected_subject: Optional[str] = Field(default=None, max_length=120)
    expected_category: Optional[str] = Field(default=None, max_length=64)


class PostOut(BaseModel):
    id: int
    tenant_id: str
    external_id: str
    title: str
    body: str
    expected_subject: Optional[str] = None
    expected_category: Optional[str] = None
    has_embedding: bool
    created_at: datetime


class CandidateMatchOut(BaseModel):
    suggestion_id: Optional[int] = None
    image_id: int
    filename: str
    subject: str
    category: str
    caption: str
    confidence: float
    similarity_score: float
    guard_passed: bool
    guard_reason: str
    guard_details: Dict[str, Any] = Field(default_factory=dict)
    rank: int


class PostImageMatchResponse(BaseModel):
    post_id: int
    post_title: str
    status: Literal["matched", "no_confident_match"]
    explanation: str
    best_match: Optional[CandidateMatchOut] = None
    suggestions: List[CandidateMatchOut] = Field(default_factory=list)
    rejected_candidates: List[CandidateMatchOut] = Field(default_factory=list)


class ForceMatchCheckRequest(BaseModel):
    image_id: int = Field(..., ge=1)


class ReviewActionRequest(BaseModel):
    reviewer: str = Field(..., min_length=2, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=1000)


class ReviewOut(BaseModel):
    suggestion_id: int
    post_id: int
    image_id: int
    similarity_score: float
    guard_passed: bool
    guard_reason: str
    decision: Optional[str] = None
    reviewer: Optional[str] = None
    notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None


class CostLogOut(BaseModel):
    id: int
    tenant_id: str
    batch_job_id: Optional[int]
    operation: str
    resource_type: str
    resource_id: int
    model_name: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    provider_mode: str
    created_at: datetime


class CostSummaryOut(BaseModel):
    tenant_id: str
    total_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_cost_usd: float
    daily_budget_usd: float
    budget_remaining_usd: float
    by_operation: Dict[str, Dict[str, Any]]
