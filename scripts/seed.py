"""Seed database with corpus images, run batch vision+embedding job, and seed demo posts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import build_ai_provider
from app.config import get_settings
from app.db.models import Base
from app.db.session import SessionLocal, get_engine
from app.jobs.batch_processor import BatchVisionProcessor
from app.schemas.api import ImageIngestItem, PostCreateRequest
from app.services.ingestion import register_images_idempotently
from app.services.matching import MatchingService
from scripts.download_corpus import IMAGES_DIR, ensure_corpus

DEMO_POSTS = [
    PostCreateRequest(
        external_id="post-red-fox-behavior",
        title="The behavior of red foxes in autumn woodlands",
        body="Red foxes are solitary, adaptable hunters that forage across forest clearings and autumn foliage.",
    ),
    PostCreateRequest(
        external_id="post-vulpes-vulpes-winter",
        title="Tracking Vulpes vulpes across winter snow",
        body="Observing Vulpes vulpes hunting voles beneath winter snowpack reveals remarkable acoustic precision.",
    ),
    PostCreateRequest(
        external_id="post-gray-wolf-pack",
        title="Pack dynamics of the gray wolf",
        body="Canis lupus coordinates group hunts through misty pine forests and rugged terrain.",
    ),
    PostCreateRequest(
        external_id="post-quantum-no-match",
        title="Error correction in quantum computing processors",
        body="Superconducting qubits and microchip cryostats require fault-tolerant surface codes.",
    ),
]


def seed(tenant_id: str = "default", download_wikimedia: bool = False) -> None:
    settings = get_settings()
    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    manifest = ensure_corpus(download_wikimedia=download_wikimedia)
    items = [
        ImageIngestItem(
            filename=entry["filename"],
            storage_path=str(IMAGES_DIR / entry["filename"]),
            license_info=entry.get("license"),
            source_hint=entry.get("subject_hint"),
        )
        for entry in manifest
    ]

    db = SessionLocal()
    try:
        images, created = register_images_idempotently(db, tenant_id, items)
        print(f"Registered {len(images)} corpus images ({created} newly created) for tenant='{tenant_id}'.")

        ai_provider = build_ai_provider(settings)
        processor = BatchVisionProcessor(db=db, settings=settings, ai_provider=ai_provider)
        job, is_new = processor.create_or_get_job(
            tenant_id=tenant_id,
            idempotency_key="seed-initial-corpus-v1",
        )
        if is_new or job.status not in ("completed", "completed_with_alerts"):
            job = processor.execute_job(job_id=job.id)
        print(
            f"Batch job id={job.id} status={job.status} total={job.total_items} "
            f"processed={job.processed_items} flagged_low_conf={job.flagged_items} failed={job.failed_items}"
        )

        matcher = MatchingService(db=db, settings=settings, ai_provider=ai_provider)
        for post_req in DEMO_POSTS:
            post = matcher.upsert_post(tenant_id=tenant_id, payload=post_req)
            print(f"Seeded post id={post.id} external_id={post.external_id}")
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed FlyRank image matching database")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--wikimedia", action="store_true")
    args = parser.parse_args()
    seed(tenant_id=args.tenant, download_wikimedia=args.wikimedia)


if __name__ == "__main__":
    main()
