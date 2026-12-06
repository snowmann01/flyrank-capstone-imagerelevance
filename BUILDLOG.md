# Build Log — AI-Assisted Development Record

This log records how AI assistance was used during the build, what had to be corrected or hardened manually, and key engineering decisions owned by the author.

## Phase 1 — Design & Repository Setup
- **What AI helped with**: Drafting the initial 9-table PostgreSQL schema, REST endpoint list, and `DESIGN.md` structure from the capstone brief.
- **What I changed / caught**: Added an explicit `tenant_id` column and composite unique constraints (`uq_images_tenant_sha256`, `uq_posts_tenant_external_id`, `uq_batch_jobs_tenant_idemp`) across every domain table so multi-tenant isolation and idempotency are enforced at the database layer rather than only in application memory.

## Phase 2 — Vision Pipeline, Migrations & Cost Tracking
- **What AI helped with**: Generating SQLAlchemy 2.0 ORM models, Alembic initial migration `0001_initial_schema.py`, and the Gemini REST client boilerplate.
- **What I changed / caught**:
  - Caught a Pydantic validator bug in `VisionMetadata` where a shared validator lowercased short `caption` strings alongside `subject`; split `normalize_subject` from `strip_non_empty` so captions preserve natural casing.
  - Replaced `tuple[...]` PEP 585 generic annotations with `typing.Tuple[...]` and `Optional[...]` for compatibility with Python 3.9 runtime inspection in SQLAlchemy and FastAPI.
  - Added a fresh `SessionLocal()` inside the FastAPI `BackgroundTasks` runner (`_run_batch_job_background`) because request-scoped DB sessions close before background execution finishes.

## Phase 3 — Matching Engine & Mismatch Guard
- **What AI helped with**: Drafting the cosine similarity ranking service and initial `MismatchGuard` rule checks.
- **What I changed / caught**:
  - Updated `infer_post_intent` so post `title` is evaluated before `body` — otherwise comparative sentences like *"Unlike wolves, red foxes hunt solo"* misclassified the expected subject as `gray wolf`.
  - Added canonical species/synonym mapping (`"Vulpes vulpes"` -> `"red fox"`, `"Canis lupus"` -> `"gray wolf"`) so both semantic embeddings and the symbolic Mismatch Guard handle scientific names consistently.

## Phase 4 — Review API, Evaluation & Probes
- **What AI helped with**: Scaffolding pytest fixtures, `eval/run_eval.py`, and `scripts/run_probes.py`.
- **What I changed / caught**: Verified every Acceptance Probe (1–6) and `pytest` run against real executed outputs before pasting into `EVIDENCE.md`.
