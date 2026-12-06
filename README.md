# AI Image Understanding & Content Matching Engine (`flyrank-capstone-imagerelevance`)

A production-minded backend service that ingests an image corpus, generates schema-validated structured metadata using **Gemini Flash** (with a deterministic offline provider for CI/testing), embeds captions and blog posts into a shared semantic vector space, and protects every recommendation with a **Mismatch Guard** so confident matches surface cleanly while uncertain or wrong matches (like a wolf photo on a red-fox post) are safely refused with human-readable explanations.

## Architecture Overview

```
                     +----------------------------------+
   48-Image Corpus   |  BatchVisionProcessor (async)    |
   (corpus/images)   |  retries + idempotency + alerts  |
          |          +----------------+-----------------+
          v                           |
   POST /images/ingest                v
   (SHA-256 idempotent)    Gemini Flash / Deterministic AI
                                      |
                           Pydantic VisionMetadata
                           (confidence < 0.65 -> flagged)
                                      |
                                      v
                           image_tags + image_embeddings
                                      |
   POST /posts -----------------------+-----------------------> post_embeddings
                                                                      |
   GET /posts/{id}/images                                             v
          +-------------------------------------------> Cosine Similarity Ranking
                                                                      |
                                                                      v
                                                        +-------------+-------------+
                                                        |       Mismatch Guard      |
                                                        | - confidence >= 0.65      |
                                                        | - category & subject match|
                                                        | - similarity >= 0.62      |
                                                        +------+-------------+------+
                                                               |             |
                                                        [PASS] v             v [REJECT]
                                                    Suggested Image   "no_confident_match"
                                                    + guard_reason     + rejection reasons
                                                               |
                                                               v
                                                Review API: approve / reject / inspect
```

### Layered Project Structure
- `app/api/` — HTTP layer with strict Pydantic boundary validation (`400`/`422` on invalid input, `X-Tenant-ID` tenant isolation)
- `app/services/` — Domain services (`ingestion.py`, `matching.py`, `review.py`, `cost_tracker.py` with daily budget guard)
- `app/guard/` — Standalone `MismatchGuard` safety module (`mismatch_guard.py`)
- `app/jobs/` — Asynchronous `BatchVisionProcessor` with exponential backoff retries, idempotency keys, and failure alerting
- `app/ai/` — `GeminiAIProvider` (Gemini 2.5 Flash structured JSON + `gemini-embedding-001` `SEMANTIC_SIMILARITY`) and `DeterministicAIProvider`
- `app/db/` & `alembic/` — SQLAlchemy 2.0 ORM models and Alembic migrations (`0001_initial_schema.py`) for PostgreSQL

## Quick Start (Clean Machine)

### 1. Configure Environment
```bash
cp .env.example .env
# Set GEMINI_API_KEY=<your free Google AI Studio key> in .env
# Or set AI_PROVIDER=deterministic for zero-key offline evaluation
```

### 2. Run with Docker Compose (PostgreSQL + FastAPI)
```bash
docker compose up --build -d
```

### 3. Seed Corpus & Run Batch Pipeline
```bash
# Optionally fetch real public-domain thumbnails from Wikimedia Commons first:
# python scripts/download_corpus.py --wikimedia

python scripts/seed.py
```

### 4. Run Evaluation & Probes
```bash
# Measure Top-1 precision on eval/eval_dataset.json
python eval/run_eval.py

# Run all 6 acceptance probes end-to-end
python scripts/run_probes.py

# Run unit & API integration tests
pytest -v
```

### Local Python Setup (Without Docker)
```bash
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
alembic upgrade head
python scripts/seed.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Evaluation Results

Measured on the 14-post labeled dataset ([eval/eval_dataset.json](eval/eval_dataset.json)):
- **Positive Labeled Posts**: 12 (across `red fox` / `Vulpes vulpes`, `gray wolf`, `domestic dog`, `brown bear`, `white-tailed deer`, `forest landscape`)
- **Top-1 Image Precision**: **12/12 (100.0%)** (`AI_PROVIDER=deterministic`)
- **Top-1 Subject Precision**: **12/12 (100.0%)**
- **Out-of-Domain Negative Refusal Rate**: **2/2 (100.0%)** (`quantum computing`, `sourdough bread` refused with `no_confident_match`)

## Key API Endpoints
- `GET /health` — Health & DB readiness check
- `POST /images/ingest` & `GET /images` — Idempotent corpus registration and status inspection
- `POST /jobs/vision-batch` & `GET /jobs/{job_id}` — Asynchronous batch vision tagging + embedding
- `POST /posts` & `GET /posts/{post_id}/images` — Post embedding & guarded image matching
- `POST /posts/{post_id}/match-check` — Force-evaluate a specific `(post_id, image_id)` pair through the Mismatch Guard
- `GET /reviews`, `POST /reviews/{suggestion_id}/approve`, `POST /reviews/{suggestion_id}/reject` — Human-in-the-loop review workflow
- `GET /costs` & `GET /costs/summary` — Per-call AI token/cost ledger and daily budget utilization

## Honest Limitations
1. **Vector similarity at ~50-image scale**: Embeddings are stored as JSON float arrays in PostgreSQL and ranked in Python via cosine similarity. At >10,000 images, migrating the `vector` column to `pgvector` with an HNSW/IVFFlat index is recommended.
2. **Offline vs. live Gemini accuracy**: Evaluation precision (`100.0%` on 12 positive + 2 negative posts) was measured using the deterministic offline provider and synthetic corpus fixtures. When using `AI_PROVIDER=gemini`, run `python scripts/download_corpus.py --wikimedia` (real wildlife photos) so Gemini Flash inspects photographic subjects rather than synthetic placeholder shapes, and re-tune `MIN_SIMILARITY_THRESHOLD` for `gemini-embedding-001` score distributions.
3. **Rule-based intent extraction**: `MismatchGuard` relies on a curated alias map (`Vulpes vulpes` -> `red fox`, `Canis lupus` -> `gray wolf`) to detect sibling-species conflicts; adding new domain categories requires extending `SUBJECT_ALIASES` or adding a structured post-intent extractor call.
