from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import Callable, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.base import AIProviderBundle, AIProviderError, BudgetExceededError, InvalidModelOutputError
from app.config import Settings
from app.db.models import BatchJob, Image, ImageEmbedding, ImageTag
from app.services.cost_tracker import CostTracker

logger = logging.getLogger(__name__)


def build_image_embedding_text(tag: ImageTag) -> str:
    """Create canonical text representation of an image's validated metadata for embedding."""
    attrs = ", ".join(tag.attributes)
    return f"Subject: {tag.subject}. Category: {tag.category}. Attributes: {attrs}. Caption: {tag.caption}"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BatchVisionProcessor:
    """Runs vision tagging and image embedding generation as a resilient batch job.

    Features:
    - Idempotent job creation via (tenant_id, idempotency_key)
    - Exponential backoff retries on transient provider or invalid-schema errors
    - Low-confidence flagging (< min_vision_confidence) instead of silent acceptance
    - Per-call cost tracking and budget guard enforcement
    - Failure alert recording when any item fails permanently
    """

    def __init__(
        self,
        db: Session,
        settings: Settings,
        ai_provider: AIProviderBundle,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._db = db
        self._settings = settings
        self._ai = ai_provider
        self._costs = CostTracker(db, settings)
        self._sleep = sleep_fn

    def create_or_get_job(
        self,
        tenant_id: str,
        idempotency_key: str,
        image_ids: Optional[List[int]] = None,
        reprocess_all: bool = False,
    ) -> Tuple[BatchJob, bool]:
        """Return (job, is_new). Re-using an existing idempotency_key returns the existing job."""
        existing = self._db.scalar(
            select(BatchJob).where(
                BatchJob.tenant_id == tenant_id,
                BatchJob.idempotency_key == idempotency_key,
            )
        )
        if existing is not None:
            return existing, False

        targets = self._select_targets(tenant_id, image_ids=image_ids, reprocess_all=reprocess_all)
        job = BatchJob(
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            job_type="vision_and_embed",
            status="queued",
            total_items=len(targets),
        )
        self._db.add(job)
        self._db.commit()
        self._db.refresh(job)
        return job, True

    def execute_job(
        self,
        job_id: int,
        image_ids: Optional[List[int]] = None,
        reprocess_all: bool = False,
    ) -> BatchJob:
        """Process all target images for the given batch job."""
        job = self._db.get(BatchJob, job_id)
        if job is None:
            raise ValueError(f"BatchJob {job_id} not found")

        if job.status in ("completed", "completed_with_alerts"):
            return job

        targets = self._select_targets(
            job.tenant_id,
            image_ids=image_ids,
            reprocess_all=reprocess_all,
        )
        job.status = "running"
        job.total_items = len(targets)
        self._db.commit()

        calls_in_run = 0
        errors: List[str] = []

        for image in targets:
            image.status = "processing"
            image.failure_reason = None
            self._db.flush()

            try:
                calls_in_run = self._process_single_image(job, image, calls_in_run)
                job.processed_items += 1
                if image.status == "flagged_low_confidence":
                    job.flagged_items += 1
            except BudgetExceededError as exc:
                image.status = "failed"
                image.failure_reason = str(exc)
                job.failed_items += 1
                errors.append(f"image_id={image.id}: {exc}")
                logger.error("ALERT batch_job=%s budget exceeded: %s", job.id, exc)
                break
            except Exception as exc:  # noqa: BLE001
                image.status = "failed"
                image.failure_reason = str(exc)
                job.failed_items += 1
                errors.append(f"image_id={image.id} ({image.filename}): {exc}")
                logger.error("ALERT batch_job=%s image_id=%s failed: %s", job.id, image.id, exc)
            finally:
                self._db.commit()

        if errors:
            job.alert_triggered = True
            job.error_summary = "; ".join(errors[:10])
            job.status = "completed_with_alerts" if job.processed_items > 0 else "failed"
        else:
            job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        self._db.commit()
        self._db.refresh(job)
        return job

    def _select_targets(
        self,
        tenant_id: str,
        image_ids: Optional[List[int]],
        reprocess_all: bool,
    ) -> List[Image]:
        stmt = select(Image).where(Image.tenant_id == tenant_id).order_by(Image.id.asc())
        if image_ids:
            stmt = stmt.where(Image.id.in_(image_ids))
        elif not reprocess_all:
            stmt = stmt.where(Image.status.in_(["pending", "failed"]))
        return list(self._db.scalars(stmt).all())

    def _process_single_image(self, job: BatchJob, image: Image, calls_in_run: int) -> int:
        vision_res = self._call_with_retries(
            job=job,
            fn=lambda: self._ai.analyze_image(
                image_path=image.storage_path,
                filename=image.filename,
                source_hint=image.source_hint,
            ),
            calls_in_run=calls_in_run,
            tenant_id=job.tenant_id,
        )
        calls_in_run += 1

        self._costs.record(
            tenant_id=job.tenant_id,
            batch_job_id=job.id,
            operation="vision_tag",
            resource_type="image",
            resource_id=image.id,
            model_name=vision_res.model_name,
            input_tokens=vision_res.input_tokens,
            output_tokens=vision_res.output_tokens,
            estimated_cost_usd=vision_res.estimated_cost_usd,
            provider_mode=vision_res.provider_mode,
        )

        meta = vision_res.metadata
        is_low_conf = meta.confidence < self._settings.min_vision_confidence

        existing_tag = self._db.scalar(select(ImageTag).where(ImageTag.image_id == image.id))
        if existing_tag is None:
            tag = ImageTag(
                tenant_id=job.tenant_id,
                image_id=image.id,
                subject=meta.subject,
                category=meta.category.value,
                attributes=meta.attributes,
                caption=meta.caption,
                confidence=meta.confidence,
                model_name=vision_res.model_name,
                flagged_low_confidence=is_low_conf,
            )
            self._db.add(tag)
        else:
            existing_tag.subject = meta.subject
            existing_tag.category = meta.category.value
            existing_tag.attributes = meta.attributes
            existing_tag.caption = meta.caption
            existing_tag.confidence = meta.confidence
            existing_tag.model_name = vision_res.model_name
            existing_tag.flagged_low_confidence = is_low_conf
            tag = existing_tag

        self._db.flush()

        # Idempotent embedding: skip re-embedding if canonical text hash already matches
        embed_text = build_image_embedding_text(tag)
        digest = text_sha256(embed_text)
        existing_emb = self._db.scalar(select(ImageEmbedding).where(ImageEmbedding.image_id == image.id))
        if existing_emb is None or existing_emb.text_hash != digest:
            emb_res = self._call_with_retries(
                job=job,
                fn=lambda: self._ai.embed_text(embed_text, task_type="SEMANTIC_SIMILARITY"),
                calls_in_run=calls_in_run,
                tenant_id=job.tenant_id,
            )
            calls_in_run += 1

            self._costs.record(
                tenant_id=job.tenant_id,
                batch_job_id=job.id,
                operation="embed_image",
                resource_type="image",
                resource_id=image.id,
                model_name=emb_res.model_name,
                input_tokens=emb_res.input_tokens,
                output_tokens=0,
                estimated_cost_usd=emb_res.estimated_cost_usd,
                provider_mode=emb_res.provider_mode,
            )

            if existing_emb is None:
                self._db.add(
                    ImageEmbedding(
                        tenant_id=job.tenant_id,
                        image_id=image.id,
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

        image.status = "flagged_low_confidence" if is_low_conf else "tagged"
        image.failure_reason = (
            f"Flagged: vision confidence {meta.confidence:.2f} below minimum {self._settings.min_vision_confidence:.2f}"
            if is_low_conf
            else None
        )
        return calls_in_run

    def _call_with_retries(self, job: BatchJob, fn, calls_in_run: int, tenant_id: str):
        last_exc: Optional[Exception] = None
        max_attempts = self._settings.max_batch_retries
        for attempt in range(1, max_attempts + 1):
            self._costs.check_budget(tenant_id, calls_so_far_in_run=calls_in_run)
            try:
                return fn()
            except BudgetExceededError:
                raise
            except (InvalidModelOutputError, AIProviderError) as exc:
                last_exc = exc
                if attempt < max_attempts:
                    job.retries_total += 1
                    delay = self._settings.retry_base_delay_seconds * (2 ** (attempt - 1))
                    if delay > 0:
                        self._sleep(delay)
        assert last_exc is not None
        raise last_exc
