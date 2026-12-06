from __future__ import annotations

import re

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.ai import AIProviderBundle, AIProviderError, build_ai_provider
from app.config import Settings, get_settings
from app.db.session import get_db

TENANT_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def get_tenant_id(
    x_tenant_id: str = Header(default="default", alias="X-Tenant-ID"),
) -> str:
    """Validate and return the tenant identifier from request headers."""
    cleaned = x_tenant_id.strip()
    if not TENANT_PATTERN.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Tenant-ID must be 1-64 characters of [a-zA-Z0-9_-]",
        )
    return cleaned


def get_ai_provider(settings: Settings = Depends(get_settings)) -> AIProviderBundle:
    """Provide the configured AI provider bundle."""
    try:
        return build_ai_provider(settings)
    except AIProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def get_db_session(db: Session = Depends(get_db)) -> Session:
    return db
