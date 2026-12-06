from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.base import AIProviderBundle
from app.config import Settings
from app.db.models import Image, ImageEmbedding, ImageTag, Post, PostEmbedding, Suggestion
from app.guard.mismatch_guard import MismatchGuard
from app.schemas.api import CandidateMatchOut, PostCreateRequest, PostImageMatchResponse
from app.services.cost_tracker import CostTracker


class ResourceNotFoundError(LookupError):
    """Raised when a tenant-scoped post or image cannot be found."""


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _post_text_hash(title: str, body: str) -> str:
    return hashlib.sha256(f"{title}\n\n{body}".encode("utf-8")).hexdigest()


class MatchingService:
    """Handles post embedding, similarity ranking, Mismatch Guard checks, and suggestion persistence."""

    def __init__(self, db: Session, settings: Settings, ai_provider: AIProviderBundle) -> None:
        self._db = db
        self._settings = settings
        self._ai = ai_provider
        self._costs = CostTracker(db, settings)
        self._guard = MismatchGuard(
            min_confidence=settings.min_vision_confidence,
            min_similarity=settings.min_similarity_threshold,
        )

    def upsert_post(self, tenant_id: str, payload: PostCreateRequest) -> Post:
        """Create or update a post idempotently and compute its semantic embedding if changed."""
        post = self._db.scalar(
            select(Post).where(
                Post.tenant_id == tenant_id,
                Post.external_id == payload.external_id,
            )
        )
        if post is None:
            post = Post(
                tenant_id=tenant_id,
                external_id=payload.external_id,
                title=payload.title,
                body=payload.body,
                expected_subject=payload.expected_subject,
                expected_category=payload.expected_category,
            )
            self._db.add(post)
            self._db.flush()
        else:
            post.title = payload.title
            post.body = payload.body
            post.expected_subject = payload.expected_subject
            post.expected_category = payload.expected_category
            self._db.flush()

        content = f"{post.title}\n\n{post.body}"
        digest = _post_text_hash(post.title, post.body)
        existing_emb = self._db.scalar(select(PostEmbedding).where(PostEmbedding.post_id == post.id))

        if existing_emb is None or existing_emb.text_hash != digest:
            self._costs.check_budget(tenant_id)
            emb_res = self._ai.embed_text(content, task_type="SEMANTIC_SIMILARITY")
            self._costs.record(
                tenant_id=tenant_id,
                operation="embed_post",
                resource_type="post",
                resource_id=post.id,
                model_name=emb_res.model_name,
                input_tokens=emb_res.input_tokens,
                output_tokens=0,
                estimated_cost_usd=emb_res.estimated_cost_usd,
                provider_mode=emb_res.provider_mode,
            )
            if existing_emb is None:
                self._db.add(
                    PostEmbedding(
                        tenant_id=tenant_id,
                        post_id=post.id,
                        model_name=emb_res.model_name,
                        dimensions=len(emb_res.vector),
                        vector=emb_res.vector,
                        text_hash=digest,
                    )
                )
            else:
                existing_emb.model_name = emb_res.model_name
                existing_emb.dimensions = len(emb_res.vector)
                existing_emb.vector = emb_res.vector
                existing_emb.text_hash = digest

        self._db.commit()
        self._db.refresh(post)
        return post

    def match_images_for_post(
        self,
        tenant_id: str,
        post_id: int,
        top_k: int = 5,
    ) -> PostImageMatchResponse:
        """Rank all embedded images for a post and filter through the Mismatch Guard."""
        post = self._db.scalar(
            select(Post).where(Post.tenant_id == tenant_id, Post.id == post_id)
        )
        if post is None:
            raise ResourceNotFoundError(f"Post {post_id} not found for tenant '{tenant_id}'")

        post_emb = self._db.scalar(select(PostEmbedding).where(PostEmbedding.post_id == post.id))
        if post_emb is None:
            raise ResourceNotFoundError(f"Post {post_id} has no computed embedding")

        rows = self._db.execute(
            select(Image, ImageTag, ImageEmbedding)
            .join(ImageTag, ImageTag.image_id == Image.id)
            .join(ImageEmbedding, ImageEmbedding.image_id == Image.id)
            .where(Image.tenant_id == tenant_id)
        ).all()

        if not rows:
            return PostImageMatchResponse(
                post_id=post.id,
                post_title=post.title,
                status="no_confident_match",
                explanation="No processed images exist in the corpus for this tenant.",
            )

        scored: List[Tuple[float, Image, ImageTag]] = []
        for img, tag, emb in rows:
            sim = cosine_similarity(post_emb.vector, emb.vector)
            scored.append((sim, img, tag))

        scored.sort(key=lambda item: item[0], reverse=True)

        passing: List[CandidateMatchOut] = []
        rejected: List[CandidateMatchOut] = []

        for rank_idx, (sim, img, tag) in enumerate(scored[: max(top_k, 10)], start=1):
            decision = self._guard.evaluate(
                post_title=post.title,
                post_body=post.body,
                detected_subject=tag.subject,
                detected_category=tag.category,
                vision_confidence=tag.confidence,
                similarity_score=sim,
                image_status=img.status,
                explicit_subject=post.expected_subject,
                explicit_category=post.expected_category,
            )
            suggestion = self._upsert_suggestion(
                tenant_id=tenant_id,
                post_id=post.id,
                image_id=img.id,
                similarity_score=round(sim, 4),
                guard_passed=decision.passed,
                guard_reason=decision.reason,
                guard_details=decision.model_dump(),
                rank=rank_idx,
            )
            candidate = CandidateMatchOut(
                suggestion_id=suggestion.id,
                image_id=img.id,
                filename=img.filename,
                subject=tag.subject,
                category=tag.category,
                caption=tag.caption,
                confidence=tag.confidence,
                similarity_score=round(sim, 4),
                guard_passed=decision.passed,
                guard_reason=decision.reason,
                guard_details=decision.model_dump(),
                rank=rank_idx,
            )
            if decision.passed:
                passing.append(candidate)
            else:
                rejected.append(candidate)

        self._db.commit()

        if passing:
            best = passing[0]
            return PostImageMatchResponse(
                post_id=post.id,
                post_title=post.title,
                status="matched",
                explanation=best.guard_reason,
                best_match=best,
                suggestions=passing[:top_k],
                rejected_candidates=rejected[:top_k],
            )

        top_rejection = rejected[0].guard_reason if rejected else "No candidates available"
        return PostImageMatchResponse(
            post_id=post.id,
            post_title=post.title,
            status="no_confident_match",
            explanation=(
                f"No confident match: 0 of {len(scored)} candidates cleared the mismatch guard. "
                f"Top candidate refused because: {top_rejection}"
            ),
            best_match=None,
            suggestions=[],
            rejected_candidates=rejected[:top_k],
        )

    def force_check_candidate(
        self,
        tenant_id: str,
        post_id: int,
        image_id: int,
    ) -> CandidateMatchOut:
        """Evaluate a specific image against a post through the Mismatch Guard."""
        post = self._db.scalar(
            select(Post).where(Post.tenant_id == tenant_id, Post.id == post_id)
        )
        if post is None:
            raise ResourceNotFoundError(f"Post {post_id} not found for tenant '{tenant_id}'")

        post_emb = self._db.scalar(select(PostEmbedding).where(PostEmbedding.post_id == post.id))
        if post_emb is None:
            raise ResourceNotFoundError(f"Post {post_id} has no computed embedding")

        row = self._db.execute(
            select(Image, ImageTag, ImageEmbedding)
            .join(ImageTag, ImageTag.image_id == Image.id)
            .join(ImageEmbedding, ImageEmbedding.image_id == Image.id)
            .where(Image.tenant_id == tenant_id, Image.id == image_id)
        ).first()
        if row is None:
            raise ResourceNotFoundError(
                f"Tagged and embedded image {image_id} not found for tenant '{tenant_id}'"
            )

        img, tag, emb = row
        sim = cosine_similarity(post_emb.vector, emb.vector)
        decision = self._guard.evaluate(
            post_title=post.title,
            post_body=post.body,
            detected_subject=tag.subject,
            detected_category=tag.category,
            vision_confidence=tag.confidence,
            similarity_score=sim,
            image_status=img.status,
            explicit_subject=post.expected_subject,
            explicit_category=post.expected_category,
        )
        suggestion = self._upsert_suggestion(
            tenant_id=tenant_id,
            post_id=post.id,
            image_id=img.id,
            similarity_score=round(sim, 4),
            guard_passed=decision.passed,
            guard_reason=decision.reason,
            guard_details=decision.model_dump(),
            rank=1,
        )
        self._db.commit()

        return CandidateMatchOut(
            suggestion_id=suggestion.id,
            image_id=img.id,
            filename=img.filename,
            subject=tag.subject,
            category=tag.category,
            caption=tag.caption,
            confidence=tag.confidence,
            similarity_score=round(sim, 4),
            guard_passed=decision.passed,
            guard_reason=decision.reason,
            guard_details=decision.model_dump(),
            rank=1,
        )

    def _upsert_suggestion(
        self,
        *,
        tenant_id: str,
        post_id: int,
        image_id: int,
        similarity_score: float,
        guard_passed: bool,
        guard_reason: str,
        guard_details: dict,
        rank: int,
    ) -> Suggestion:
        existing = self._db.scalar(
            select(Suggestion).where(
                Suggestion.tenant_id == tenant_id,
                Suggestion.post_id == post_id,
                Suggestion.image_id == image_id,
            )
        )
        if existing is None:
            suggestion = Suggestion(
                tenant_id=tenant_id,
                post_id=post_id,
                image_id=image_id,
                similarity_score=similarity_score,
                guard_passed=guard_passed,
                guard_reason=guard_reason,
                guard_details=guard_details,
                rank=rank,
            )
            self._db.add(suggestion)
            self._db.flush()
            return suggestion

        existing.similarity_score = similarity_score
        existing.guard_passed = guard_passed
        existing.guard_reason = guard_reason
        existing.guard_details = guard_details
        existing.rank = rank
        self._db.flush()
        return existing
