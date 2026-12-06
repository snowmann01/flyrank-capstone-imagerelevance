from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Image(Base):
    """Registered corpus image scoped to a tenant."""

    __tablename__ = "images"
    __table_args__ = (
        UniqueConstraint("tenant_id", "content_sha256", name="uq_images_tenant_sha256"),
        Index("ix_images_tenant_status", "tenant_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    license_info: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source_hint: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    tag: Mapped[Optional["ImageTag"]] = relationship(back_populates="image", uselist=False, cascade="all, delete-orphan")
    embedding: Mapped[Optional["ImageEmbedding"]] = relationship(back_populates="image", uselist=False, cascade="all, delete-orphan")


class ImageTag(Base):
    """Schema-validated structured metadata produced by a vision model."""

    __tablename__ = "image_tags"
    __table_args__ = (
        UniqueConstraint("image_id", name="uq_image_tags_image_id"),
        Index("ix_image_tags_tenant_category", "tenant_id", "category"),
        Index("ix_image_tags_tenant_subject", "tenant_id", "subject"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    subject: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    attributes: Mapped[List[str]] = mapped_column(JSON, nullable=False)
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    flagged_low_confidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    image: Mapped["Image"] = relationship(back_populates="tag")


class ImageEmbedding(Base):
    """Semantic embedding vector computed from an image's structured caption and tags."""

    __tablename__ = "image_embeddings"
    __table_args__ = (
        UniqueConstraint("image_id", name="uq_image_embeddings_image_id"),
        Index("ix_image_embeddings_tenant_id", "tenant_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[List[float]] = mapped_column(JSON, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    image: Mapped["Image"] = relationship(back_populates="embedding")


class Post(Base):
    """Blog post / article seeking an editorial image."""

    __tablename__ = "posts"
    __table_args__ = (
        UniqueConstraint("tenant_id", "external_id", name="uq_posts_tenant_external_id"),
        Index("ix_posts_tenant_id", "tenant_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    external_id: Mapped[str] = mapped_column(String(120), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    expected_subject: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    expected_category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    embedding: Mapped[Optional["PostEmbedding"]] = relationship(back_populates="post", uselist=False, cascade="all, delete-orphan")


class PostEmbedding(Base):
    """Semantic embedding vector computed from a post's title and body."""

    __tablename__ = "post_embeddings"
    __table_args__ = (
        UniqueConstraint("post_id", name="uq_post_embeddings_post_id"),
        Index("ix_post_embeddings_tenant_id", "tenant_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[List[float]] = mapped_column(JSON, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    post: Mapped["Post"] = relationship(back_populates="embedding")


class BatchJob(Base):
    """Asynchronous batch job state with idempotency key and failure alerts."""

    __tablename__ = "batch_jobs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "idempotency_key", name="uq_batch_jobs_tenant_idemp"),
        Index("ix_batch_jobs_tenant_status", "tenant_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False, default="vision_and_embed")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    total_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    flagged_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retries_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    alert_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class Suggestion(Base):
    """Ranked candidate evaluation persisted for auditability and human review."""

    __tablename__ = "suggestions"
    __table_args__ = (
        Index("ix_suggestions_tenant_post", "tenant_id", "post_id"),
        Index("ix_suggestions_tenant_guard", "tenant_id", "guard_passed"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    guard_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    guard_reason: Mapped[str] = mapped_column(Text, nullable=False)
    guard_details: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    review: Mapped[Optional["ReviewDecision"]] = relationship(back_populates="suggestion", uselist=False, cascade="all, delete-orphan")


class ReviewDecision(Base):
    """Human-in-the-loop approval or rejection of a suggested image pairing."""

    __tablename__ = "review_decisions"
    __table_args__ = (
        UniqueConstraint("suggestion_id", name="uq_review_decisions_suggestion_id"),
        Index("ix_review_decisions_tenant_decision", "tenant_id", "decision"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    suggestion_id: Mapped[int] = mapped_column(ForeignKey("suggestions.id", ondelete="CASCADE"), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(120), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    suggestion: Mapped["Suggestion"] = relationship(back_populates="review")


class CostLog(Base):
    """Per-call AI token and cost attribution ledger."""

    __tablename__ = "cost_logs"
    __table_args__ = (
        Index("ix_cost_logs_tenant_created", "tenant_id", "created_at"),
        Index("ix_cost_logs_batch_job", "batch_job_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    batch_job_id: Mapped[Optional[int]] = mapped_column(ForeignKey("batch_jobs.id", ondelete="SET NULL"), nullable=True)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(32), nullable=False)
    resource_id: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    provider_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="gemini")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
