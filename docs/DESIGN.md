# Phase 1 Design Document — AI Image Understanding & Content Matching Engine

## 1. Problem Statement
Editorial and content teams frequently pair blog posts with stock imagery by relying on filenames or manual keyword search. That approach fails on semantic equivalence (e.g., *"Vulpes vulpes"* vs. *"red fox"*) and silently ships visually similar but factually wrong matches (e.g., placing a gray wolf photo on a red-fox article).

This service ingests an image library asynchronously, extracts schema-validated structured metadata via a vision model, embeds image captions and post content into a shared semantic vector space, and places a **Mismatch Guard** in front of every recommendation so the system gives good suggestions when confident and refuses with a clear explanation when uncertain.

## 2. Explicit Non-Goal
- **No frontend SPA or full CMS UI**: The review workflow is exposed via validated REST API endpoints (plus OpenAPI/Swagger docs and CLI/table output), not a React/Vue frontend or media editor.
- **No multi-model A/B benchmarking**: One vision model (`gemini-2.5-flash`) and one embedding model (`gemini-embedding-001`) behind clean provider interfaces.

## 3. Structured Vision Output Schema
Every vision model response is strictly validated with Pydantic (`VisionMetadata`). Invalid or malformed JSON is retried (up to `MAX_BATCH_RETRIES`) and never silently accepted.

```json
{
  "subject": "red fox",
  "category": "animal",
  "attributes": ["orange fur", "wild", "forest"],
  "caption": "A red fox standing in a forest",
  "confidence": 0.94
}
```

- `subject`: non-empty normalized string (`1..100` chars)
- `category`: constrained enum / normalized taxonomy (`animal`, `landscape`, `technology`, `food`, `architecture`, `other`)
- `attributes`: `1..10` descriptive tags
- `caption`: concise semantic description (`10..500` chars)
- `confidence`: float in `[0.0, 1.0]`. Any result below `MIN_VISION_CONFIDENCE` (default `0.65`) sets image status to `flagged_low_confidence` and is excluded from confident matching.

## 4. Data Model (PostgreSQL + Alembic Migrations)
All domain tables carry `tenant_id` (indexed) for strict tenant isolation and unique constraints for idempotency:
1. `images`: `id`, `tenant_id`, `filename`, `storage_path`, `content_sha256` (unique per tenant), `status` (`pending | processing | tagged | flagged_low_confidence | failed`), `created_at`
2. `image_tags`: `id`, `tenant_id`, `image_id` (unique FK), `subject`, `category`, `attributes` (JSONB/JSON), `caption`, `confidence`, `raw_model_name`, `updated_at`
3. `image_embeddings`: `id`, `tenant_id`, `image_id` (unique FK), `model_name`, `dimensions`, `vector` (JSON/FLOAT array), `text_hash`, `created_at`
4. `posts`: `id`, `tenant_id`, `external_id` (unique per tenant), `title`, `body`, `expected_subject` (optional hint), `expected_category` (optional hint), `created_at`
5. `post_embeddings`: `id`, `tenant_id`, `post_id` (unique FK), `model_name`, `dimensions`, `vector`, `text_hash`, `created_at`
6. `batch_jobs`: `id`, `tenant_id`, `idempotency_key` (unique per tenant), `job_type`, `status`, `total_items`, `processed_items`, `flagged_items`, `failed_items`, `error_summary`, `created_at`, `completed_at`
7. `suggestions`: `id`, `tenant_id`, `post_id`, `image_id`, `similarity_score`, `guard_passed`, `guard_reason`, `rank`, `created_at`
8. `review_decisions`: `id`, `tenant_id`, `suggestion_id` (unique FK), `decision` (`approved | rejected`), `reviewer`, `notes`, `created_at`
9. `cost_logs`: `id`, `tenant_id`, `batch_job_id`, `operation` (`vision_tag | embed_image | embed_post`), `resource_type`, `resource_id`, `model_name`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `created_at`

## 5. Layered Architecture
```
HTTP Layer (app/api/)          --> Pydantic boundary validation (4xx on bad input, never 500)
       |
Service Layer (app/services/)  --> Ingestion, Matching, Review, CostTracker (with Budget Guard)
       |
Guard Layer (app/guard/)       --> MismatchGuard (pure domain rules: confidence + taxonomy + similarity)
       |
Jobs & AI (app/jobs/, app/ai/) --> Async BatchProcessor (retries, idempotency) + Gemini/Deterministic providers
       |
Data Layer (app/db/, alembic/) --> SQLAlchemy models, PostgreSQL migrations, tenant-scoped queries
```

## 6. API Surface
- `GET /health` — liveness & DB readiness check
- `POST /images/ingest` — idempotently register images (`tenant_id` via `X-Tenant-ID`, default `default`)
- `GET /images` — list images with status filter (`tagged`, `flagged_low_confidence`, `failed`)
- `POST /jobs/vision-batch` — launch async background job (idempotent via `Idempotency-Key`)
- `GET /jobs/{job_id}` — inspect batch progress, retries, flagged count, and failure alerts
- `POST /posts` — create/upsert blog post and queue/compute post embedding
- `GET /posts/{post_id}/images` — rank candidates, run Mismatch Guard, return confident suggestions or `"no confident match"` with reasons
- `POST /posts/{post_id}/match-check` — force-evaluate a specific `image_id` against a post through the Mismatch Guard (e.g., wolf-on-fox-post probe)
- `GET /reviews` — list suggestions and review status
- `POST /reviews/{suggestion_id}/approve` & `POST /reviews/{suggestion_id}/reject` — human review workflow
- `GET /costs` & `GET /costs/summary` — per-call cost log and budget guard utilization

## 7. Mismatch Guard Rules
A candidate image passes the Mismatch Guard for a post **if and only if**:
1. **Image status & confidence**: `image.status == "tagged"` and `tag.confidence >= MIN_VISION_CONFIDENCE` (0.65). Otherwise rejected: `"Low vision confidence ({score:.2f} < {min:.2f}); flagged for human review"`.
2. **Semantic similarity threshold**: `cosine_similarity(post_vector, image_vector) >= MIN_SIMILARITY_THRESHOLD` (0.62). Otherwise rejected: `"Semantic similarity below threshold ({sim:.3f} < {min:.3f})"`.
3. **Subject & category compatibility**:
   - Extract entity/subject intent from the post (explicit `expected_subject`/`expected_category` or normalized topic extraction with synonym mapping such as `vulpes vulpes -> red fox`).
   - Mutually exclusive sibling species/entities within the same category (e.g., `red fox` vs `gray wolf` / `wolf` vs `dog` vs `bear` vs `deer`) are explicitly blocked even if cosine similarity is high:
     `"Animal category mismatch: expected red fox, detected gray wolf"`.
   - Category conflicts (e.g., post expects `animal`, image is `technology`) are rejected with category mismatch explanation.

## 8. Corpus Plan (~48 Images)
- Categories (6 categories, ≥ 4 required): `red fox` (8), `gray wolf` (8), `dog` (8), `bear` (8), `deer` (8), `forest landscape` (5), plus 3 deliberately blurry/obscured/low-confidence images (`flagged_low_confidence` verification).
- Eval set: 14 labeled posts (`eval/eval_dataset.json`), including synonym posts (*"Vulpes vulpes"*), sibling trap posts (fox vs wolf), and out-of-corpus no-match posts (*"Quantum computing architectures"*).
