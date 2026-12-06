from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Image
from app.schemas.api import ImageIngestItem


class ImageNotFoundError(FileNotFoundError):
    """Raised when a registered image file does not exist on disk."""


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for an image file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def register_images_idempotently(
    db: Session,
    tenant_id: str,
    items: List[ImageIngestItem],
) -> Tuple[List[Image], int]:
    """Register images idempotently per tenant by SHA-256 content hash.

    Returns (all_matching_images, newly_created_count).
    """
    results: List[Image] = []
    created_count = 0

    for item in items:
        path = Path(item.storage_path)
        if not path.is_file():
            raise ImageNotFoundError(f"Image file does not exist: {item.storage_path}")

        digest = compute_sha256(path)
        existing = db.scalar(
            select(Image).where(
                Image.tenant_id == tenant_id,
                Image.content_sha256 == digest,
            )
        )
        if existing is not None:
            results.append(existing)
            continue

        img = Image(
            tenant_id=tenant_id,
            filename=item.filename,
            storage_path=str(path),
            content_sha256=digest,
            license_info=item.license_info,
            source_hint=item.source_hint,
            status="pending",
        )
        db.add(img)
        db.flush()
        results.append(img)
        created_count += 1

    db.commit()
    for img in results:
        db.refresh(img)
    return results, created_count
