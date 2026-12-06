from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.ai import AIProviderBundle, BudgetExceededError
from app.api.deps import get_ai_provider, get_db_session, get_tenant_id
from app.config import Settings, get_settings
from app.db.models import Post
from app.schemas.api import (
    CandidateMatchOut,
    ForceMatchCheckRequest,
    PostCreateRequest,
    PostImageMatchResponse,
    PostOut,
)
from app.services.matching import MatchingService, ResourceNotFoundError

router = APIRouter(prefix="/posts", tags=["posts"])


def _to_post_out(post: Post) -> PostOut:
    return PostOut(
        id=post.id,
        tenant_id=post.tenant_id,
        external_id=post.external_id,
        title=post.title,
        body=post.body,
        expected_subject=post.expected_subject,
        expected_category=post.expected_category,
        has_embedding=post.embedding is not None,
        created_at=post.created_at,
    )


@router.post("", response_model=PostOut, status_code=status.HTTP_201_CREATED)
def create_or_update_post(
    payload: PostCreateRequest,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    ai_provider: AIProviderBundle = Depends(get_ai_provider),
) -> PostOut:
    """Create or update a blog post and compute its semantic embedding."""
    svc = MatchingService(db=db, settings=settings, ai_provider=ai_provider)
    try:
        post = svc.upsert_post(tenant_id=tenant_id, payload=payload)
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    return _to_post_out(post)


@router.get("", response_model=List[PostOut])
def list_posts(
    limit: int = Query(default=100, ge=1, le=500),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> List[PostOut]:
    """List posts scoped to the active tenant."""
    posts = list(
        db.scalars(
            select(Post)
            .options(joinedload(Post.embedding))
            .where(Post.tenant_id == tenant_id)
            .order_by(Post.id.asc())
            .limit(limit)
        ).unique().all()
    )
    return [_to_post_out(p) for p in posts]


@router.get("/{post_id}/images", response_model=PostImageMatchResponse)
def get_post_image_matches(
    post_id: int,
    top_k: int = Query(default=5, ge=1, le=25),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    ai_provider: AIProviderBundle = Depends(get_ai_provider),
) -> PostImageMatchResponse:
    """Rank images for a post and filter through the Mismatch Guard."""
    svc = MatchingService(db=db, settings=settings, ai_provider=ai_provider)
    try:
        return svc.match_images_for_post(tenant_id=tenant_id, post_id=post_id, top_k=top_k)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/{post_id}/match-check", response_model=CandidateMatchOut)
def force_match_check(
    post_id: int,
    payload: ForceMatchCheckRequest,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    ai_provider: AIProviderBundle = Depends(get_ai_provider),
) -> CandidateMatchOut:
    """Force-evaluate a specific image against a post through the Mismatch Guard."""
    svc = MatchingService(db=db, settings=settings, ai_provider=ai_provider)
    try:
        return svc.force_check_candidate(
            tenant_id=tenant_id,
            post_id=post_id,
            image_id=payload.image_id,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
