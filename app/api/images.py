from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_db_session, get_tenant_id
from app.db.models import Image
from app.schemas.api import ImageIngestRequest, ImageOut, ImageTagOut
from app.services.ingestion import ImageNotFoundError, register_images_idempotently

router = APIRouter(prefix="/images", tags=["images"])


def _to_image_out(img: Image) -> ImageOut:
    tag_out = None
    if img.tag is not None:
        tag_out = ImageTagOut(
            subject=img.tag.subject,
            category=img.tag.category,
            attributes=img.tag.attributes,
            caption=img.tag.caption,
            confidence=img.tag.confidence,
            model_name=img.tag.model_name,
            flagged_low_confidence=img.tag.flagged_low_confidence,
        )
    return ImageOut(
        id=img.id,
        tenant_id=img.tenant_id,
        filename=img.filename,
        storage_path=img.storage_path,
        content_sha256=img.content_sha256,
        status=img.status,
        failure_reason=img.failure_reason,
        tag=tag_out,
        created_at=img.created_at,
    )


@router.post("/ingest", status_code=status.HTTP_201_CREATED)
def ingest_images(
    payload: ImageIngestRequest,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> dict:
    """Register corpus images idempotently for the active tenant."""
    try:
        images, created_count = register_images_idempotently(db, tenant_id, payload.images)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "tenant_id": tenant_id,
        "total_requested": len(payload.images),
        "newly_created": created_count,
        "images": [_to_image_out(img) for img in images],
    }


@router.get("", response_model=List[ImageOut])
def list_images(
    status_filter: Optional[str] = Query(
        default=None,
        alias="status",
        pattern="^(pending|processing|tagged|flagged_low_confidence|failed)$",
    ),
    limit: int = Query(default=100, ge=1, le=500),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> List[ImageOut]:
    """List tenant images with optional status filter."""
    stmt = (
        select(Image)
        .options(joinedload(Image.tag))
        .where(Image.tenant_id == tenant_id)
        .order_by(Image.id.asc())
        .limit(limit)
    )
    if status_filter:
        stmt = stmt.where(Image.status == status_filter)
    images = list(db.scalars(stmt).unique().all())
    return [_to_image_out(img) for img in images]


@router.get("/{image_id}", response_model=ImageOut)
def get_image(
    image_id: int,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> ImageOut:
    """Fetch a single tenant-scoped image and its validated tags."""
    img = db.scalar(
        select(Image)
        .options(joinedload(Image.tag))
        .where(Image.tenant_id == tenant_id, Image.id == image_id)
    )
    if img is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    return _to_image_out(img)
