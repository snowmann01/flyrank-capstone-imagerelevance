from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ReviewDecision, Suggestion
from app.schemas.api import ReviewOut


class SuggestionNotFoundError(LookupError):
    """Raised when a suggestion cannot be found for the active tenant."""


class ReviewService:
    """Manages human-in-the-loop approval and rejection of image match suggestions."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def list_reviews(
        self,
        tenant_id: str,
        post_id: Optional[int] = None,
        guard_passed: Optional[bool] = None,
        limit: int = 100,
    ) -> List[ReviewOut]:
        stmt = (
            select(Suggestion, ReviewDecision)
            .outerjoin(ReviewDecision, ReviewDecision.suggestion_id == Suggestion.id)
            .where(Suggestion.tenant_id == tenant_id)
            .order_by(Suggestion.id.desc())
            .limit(limit)
        )
        if post_id is not None:
            stmt = stmt.where(Suggestion.post_id == post_id)
        if guard_passed is not None:
            stmt = stmt.where(Suggestion.guard_passed == guard_passed)

        rows = self._db.execute(stmt).all()
        return [self._to_out(s, r) for s, r in rows]

    def decide(
        self,
        tenant_id: str,
        suggestion_id: int,
        decision: str,
        reviewer: str,
        notes: Optional[str] = None,
    ) -> ReviewOut:
        """Idempotently record or update a human review decision on a suggestion."""
        suggestion = self._db.scalar(
            select(Suggestion).where(
                Suggestion.tenant_id == tenant_id,
                Suggestion.id == suggestion_id,
            )
        )
        if suggestion is None:
            raise SuggestionNotFoundError(
                f"Suggestion {suggestion_id} not found for tenant '{tenant_id}'"
            )

        existing = self._db.scalar(
            select(ReviewDecision).where(ReviewDecision.suggestion_id == suggestion.id)
        )
        if existing is None:
            review = ReviewDecision(
                tenant_id=tenant_id,
                suggestion_id=suggestion.id,
                decision=decision,
                reviewer=reviewer,
                notes=notes,
            )
            self._db.add(review)
        else:
            existing.decision = decision
            existing.reviewer = reviewer
            existing.notes = notes
            review = existing

        self._db.commit()
        self._db.refresh(review)
        return self._to_out(suggestion, review)

    @staticmethod
    def _to_out(suggestion: Suggestion, review: Optional[ReviewDecision]) -> ReviewOut:
        return ReviewOut(
            suggestion_id=suggestion.id,
            post_id=suggestion.post_id,
            image_id=suggestion.image_id,
            similarity_score=suggestion.similarity_score,
            guard_passed=suggestion.guard_passed,
            guard_reason=suggestion.guard_reason,
            decision=review.decision if review else None,
            reviewer=review.reviewer if review else None,
            notes=review.notes if review else None,
            reviewed_at=review.created_at if review else None,
        )
