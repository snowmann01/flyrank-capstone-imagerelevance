from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_tenant_id
from app.schemas.api import ReviewActionRequest, ReviewOut
from app.services.review import ReviewService, SuggestionNotFoundError

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.get("", response_model=List[ReviewOut])
def list_reviews(
    post_id: Optional[int] = Query(default=None, ge=1),
    guard_passed: Optional[bool] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> List[ReviewOut]:
    """List suggested pairings, guard explanations, and human decisions."""
    return ReviewService(db).list_reviews(
        tenant_id=tenant_id,
        post_id=post_id,
        guard_passed=guard_passed,
        limit=limit,
    )


@router.post("/{suggestion_id}/approve", response_model=ReviewOut)
def approve_suggestion(
    suggestion_id: int,
    payload: ReviewActionRequest,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> ReviewOut:
    """Approve a suggested post-image pairing."""
    try:
        return ReviewService(db).decide(
            tenant_id=tenant_id,
            suggestion_id=suggestion_id,
            decision="approved",
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
    except SuggestionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/{suggestion_id}/reject", response_model=ReviewOut)
def reject_suggestion(
    suggestion_id: int,
    payload: ReviewActionRequest,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> ReviewOut:
    """Reject a suggested post-image pairing."""
    try:
        return ReviewService(db).decide(
            tenant_id=tenant_id,
            suggestion_id=suggestion_id,
            decision="rejected",
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
    except SuggestionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
