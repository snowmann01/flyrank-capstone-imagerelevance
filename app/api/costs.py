from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_tenant_id
from app.config import Settings, get_settings
from app.schemas.api import CostLogOut, CostSummaryOut
from app.services.cost_tracker import CostTracker

router = APIRouter(prefix="/costs", tags=["costs"])


@router.get("", response_model=List[CostLogOut])
def list_cost_logs(
    limit: int = Query(default=100, ge=1, le=500),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> List[CostLogOut]:
    """List per-call AI cost attribution records."""
    entries = CostTracker(db=db, settings=settings).list_logs(tenant_id=tenant_id, limit=limit)
    return [
        CostLogOut(
            id=e.id,
            tenant_id=e.tenant_id,
            batch_job_id=e.batch_job_id,
            operation=e.operation,
            resource_type=e.resource_type,
            resource_id=e.resource_id,
            model_name=e.model_name,
            input_tokens=e.input_tokens,
            output_tokens=e.output_tokens,
            estimated_cost_usd=e.estimated_cost_usd,
            provider_mode=e.provider_mode,
            created_at=e.created_at,
        )
        for e in entries
    ]


@router.get("/summary", response_model=CostSummaryOut)
def get_cost_summary(
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> CostSummaryOut:
    """Summarize total AI spend and remaining daily budget for the active tenant."""
    summary = CostTracker(db=db, settings=settings).summarize(tenant_id=tenant_id)
    return CostSummaryOut(**summary)
