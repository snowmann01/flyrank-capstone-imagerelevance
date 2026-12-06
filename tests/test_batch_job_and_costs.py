from __future__ import annotations

from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.base import EmbeddingResult, InvalidModelOutputError, VisionResult
from app.ai.deterministic import DeterministicAIProvider
from app.config import Settings
from app.db import session as db_session
from app.db.models import Base, CostLog, Image
from app.jobs.batch_processor import BatchVisionProcessor
from app.schemas.api import ImageIngestItem
from app.services.cost_tracker import CostTracker
from app.services.ingestion import register_images_idempotently


class FlakyAIProvider(DeterministicAIProvider):
    """Fails the first vision call with InvalidModelOutputError, then succeeds."""

    def __init__(self, fail_times: int = 1) -> None:
        super().__init__()
        self.fail_times = fail_times
        self.calls = 0

    def analyze_image(
        self, image_path: str, filename: str, source_hint: Optional[str] = None
    ) -> VisionResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise InvalidModelOutputError("Simulated malformed JSON from vision model")
        return super().analyze_image(image_path=image_path, filename=filename, source_hint=source_hint)


def test_batch_retries_invalid_output_and_tracks_costs(tmp_path: Path, sample_images: dict[str, Path]) -> None:
    db_url = f"sqlite:///{tmp_path / 'batch.db'}"
    db_session.configure_database(db_url)
    Base.metadata.create_all(bind=db_session.get_engine())
    db: Session = db_session.SessionLocal()
    try:
        settings = Settings(
            database_url=db_url,
            ai_provider="deterministic",
            max_batch_retries=3,
            retry_base_delay_seconds=0.0,
            daily_budget_usd=1.0,
        )
        items = [
            ImageIngestItem(filename="red_fox_autumn.jpg", storage_path=str(sample_images["red_fox_autumn.jpg"])),
            ImageIngestItem(filename="blurry_low_confidence.jpg", storage_path=str(sample_images["blurry_low_confidence.jpg"])),
        ]
        imgs, created = register_images_idempotently(db, "tenant-a", items)
        assert created == 2

        # Re-ingesting same files for same tenant must be idempotent
        imgs_again, created_again = register_images_idempotently(db, "tenant-a", items)
        assert created_again == 0
        assert [i.id for i in imgs_again] == [i.id for i in imgs]

        flaky = FlakyAIProvider(fail_times=1)
        processor = BatchVisionProcessor(db=db, settings=settings, ai_provider=flaky, sleep_fn=lambda _: None)
        job, is_new = processor.create_or_get_job(tenant_id="tenant-a", idempotency_key="job-1")
        assert is_new is True

        # Idempotent job creation
        same_job, is_new_again = processor.create_or_get_job(tenant_id="tenant-a", idempotency_key="job-1")
        assert is_new_again is False
        assert same_job.id == job.id

        done_job = processor.execute_job(job.id)
        assert done_job.status == "completed"
        assert done_job.processed_items == 2
        assert done_job.flagged_items == 1
        assert done_job.retries_total == 1

        all_imgs = list(db.scalars(select(Image).where(Image.tenant_id == "tenant-a")).all())
        statuses = {i.filename: i.status for i in all_imgs}
        assert statuses["red_fox_autumn.jpg"] == "tagged"
        assert statuses["blurry_low_confidence.jpg"] == "flagged_low_confidence"

        # 2 images * (1 vision + 1 embed) = 4 cost log rows
        cost_rows = list(db.scalars(select(CostLog).where(CostLog.tenant_id == "tenant-a")).all())
        assert len(cost_rows) == 4
    finally:
        db.close()


def test_budget_guard_triggers_alert_on_exhausted_budget(tmp_path: Path, sample_images: dict[str, Path]) -> None:
    db_url = f"sqlite:///{tmp_path / 'budget.db'}"
    db_session.configure_database(db_url)
    Base.metadata.create_all(bind=db_session.get_engine())
    db: Session = db_session.SessionLocal()
    try:
        settings = Settings(
            database_url=db_url,
            ai_provider="deterministic",
            daily_budget_usd=0.0,
            retry_base_delay_seconds=0.0,
        )
        items = [
            ImageIngestItem(filename="red_fox_autumn.jpg", storage_path=str(sample_images["red_fox_autumn.jpg"])),
        ]
        register_images_idempotently(db, "tenant-b", items)

        processor = BatchVisionProcessor(
            db=db, settings=settings, ai_provider=DeterministicAIProvider(), sleep_fn=lambda _: None
        )
        job, _ = processor.create_or_get_job(tenant_id="tenant-b", idempotency_key="job-budget")
        done = processor.execute_job(job.id)
        assert done.status == "failed"
        assert done.alert_triggered is True
        assert "Daily AI budget exhausted" in (done.error_summary or "")
        assert CostTracker(db, settings).summarize("tenant-b")["total_calls"] == 0
    finally:
        db.close()
