from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai import AIProviderBundle, build_ai_provider
from app.api.deps import get_ai_provider, get_db_session, get_tenant_id
from app.config import Settings, get_settings
from app.db import session as db_session_module
from app.db.models import BatchJob
from app.jobs.batch_processor import BatchVisionProcessor
from app.schemas.api import BatchJobCreateRequest, BatchJobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _run_batch_job_background(
    job_id: int,
    image_ids: Optional[List[int]],
    reprocess_all: bool,
    settings: Settings,
) -> None:
    """Execute batch job in its own database session off the HTTP request path."""
    db = db_session_module.SessionLocal()
    try:
        provider = build_ai_provider(settings)
        processor = BatchVisionProcessor(db=db, settings=settings, ai_provider=provider)
        processor.execute_job(job_id=job_id, image_ids=image_ids, reprocess_all=reprocess_all)
    finally:
        db.close()


def _to_job_out(job: BatchJob) -> BatchJobOut:
    return BatchJobOut(
        id=job.id,
        tenant_id=job.tenant_id,
        idempotency_key=job.idempotency_key,
        job_type=job.job_type,
        status=job.status,
        total_items=job.total_items,
        processed_items=job.processed_items,
        flagged_items=job.flagged_items,
        failed_items=job.failed_items,
        retries_total=job.retries_total,
        alert_triggered=job.alert_triggered,
        error_summary=job.error_summary,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.post("/vision-batch", response_model=BatchJobOut, status_code=status.HTTP_202_ACCEPTED)
def start_vision_batch_job(
    payload: BatchJobCreateRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False, description="Run synchronously for CLI/probe verification"),
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    ai_provider: AIProviderBundle = Depends(get_ai_provider),
) -> BatchJobOut:
    """Queue (idempotently) an asynchronous vision + embedding batch job."""
    processor = BatchVisionProcessor(db=db, settings=settings, ai_provider=ai_provider)
    job, is_new = processor.create_or_get_job(
        tenant_id=tenant_id,
        idempotency_key=payload.idempotency_key,
        image_ids=payload.image_ids,
        reprocess_all=payload.reprocess_all,
    )
    if is_new:
        if sync:
            job = processor.execute_job(
                job_id=job.id,
                image_ids=payload.image_ids,
                reprocess_all=payload.reprocess_all,
            )
        else:
            background_tasks.add_task(
                _run_batch_job_background,
                job.id,
                payload.image_ids,
                payload.reprocess_all,
                settings,
            )
    return _to_job_out(job)


@router.get("/{job_id}", response_model=BatchJobOut)
def get_job_status(
    job_id: int,
    tenant_id: str = Depends(get_tenant_id),
    db: Session = Depends(get_db_session),
) -> BatchJobOut:
    """Inspect batch job progress, retries, flagged items, and failure alerts."""
    job = db.scalar(
        select(BatchJob).where(BatchJob.tenant_id == tenant_id, BatchJob.id == job_id)
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found")
    return _to_job_out(job)
