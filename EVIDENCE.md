# Evidence of Requirements Completion

Every checkbox from Section 6 of the Capstone Brief is paired below with reproducible command output from this repository.

---

## AI Processing

### [x] Vision model produces structured output validated against a schema; invalid responses are never trusted
- Schema definition: `VisionMetadata` in `app/schemas/vision.py`, enforced via `VisionMetadata.model_validate_json(...)` in `app/ai/gemini.py`.
- Test verification (`pytest -v`):
```text
tests/test_schemas.py::test_valid_vision_metadata_normalizes_fields PASSED [ 64%]
tests/test_schemas.py::test_invalid_vision_output_rejected_by_schema[{"subject": "fox", "category": "invalid_cat", "attributes": ["fur"], "caption": "Valid length caption here", "confidence": 0.9}] PASSED [ 71%]
tests/test_schemas.py::test_invalid_vision_output_rejected_by_schema[{"subject": "fox", "category": "animal", "attributes": [], "caption": "Valid length caption here", "confidence": 0.9}] PASSED [ 78%]
tests/test_schemas.py::test_invalid_vision_output_rejected_by_schema[{"subject": "fox", "category": "animal", "attributes": ["fur"], "caption": "Valid length caption here", "confidence": 1.4}] PASSED [ 85%]
tests/test_schemas.py::test_invalid_vision_output_rejected_by_schema[{"subject": "fox", "category": "animal", "attributes": ["fur"], "caption": "short", "confidence": 0.9}] PASSED [ 92%]
tests/test_schemas.py::test_invalid_vision_output_rejected_by_schema[not valid json at all] PASSED [100%]
```

### [x] Low-confidence classifications are flagged instead of accepted
- Output from `python scripts/run_probes.py` (Probe 1):
```text
[PROBE 1] Total images=48, tagged=45, flagged_low_confidence=3
  Sample flagged image: blurry_unknown_01.jpg -> Flagged: vision confidence 0.38 below minimum 0.65
```

### [x] Images are processed through a batch background job with retries
- Implemented in `app/jobs/batch_processor.py` (`BatchVisionProcessor`) and `app/api/jobs.py` (`BackgroundTasks`).
- Verified retry on `InvalidModelOutputError` in `tests/test_batch_job_and_costs.py`:
```text
tests/test_batch_job_and_costs.py::test_batch_retries_invalid_output_and_tracks_costs PASSED [ 14%]
```
And Probe 1 seed run:
```text
Batch job id=1 status=completed total=48 processed=48 flagged_low_conf=3 failed=0
```

### [x] Vision and embedding costs are tracked per call
- Implemented in `app/services/cost_tracker.py` (`CostTracker` + `CostLog` table + daily budget guard).
- Output from `python scripts/run_probes.py` (Probe 6):
```text
[PROBE 6] Cost Summary: calls=116, total_usd=$0.004087, remaining=$0.995913
```
And budget guard enforcement test:
```text
tests/test_batch_job_and_costs.py::test_budget_guard_triggers_alert_on_exhausted_budget PASSED [ 21%]
```

---

## Matching System

### [x] Image and post embeddings are stored; posts return ranked image suggestions
- Output from `python scripts/run_probes.py` (Probe 2):
```text
[PROBE 2] Post='The behavior of red foxes' -> status=matched
  Top suggestion: red_fox_01.jpg (subject=red fox, sim=0.9687)
```

### [x] Semantic matching works for equivalent concepts — "red fox" matches "Vulpes vulpes"
- Verified in `eval/run_eval.py` (`eval-02`: *"Tracking Vulpes vulpes through winter snow"*) and `tests/test_api_endpoints.py`:
```text
eval-02   red_fox_02.jpg             red_fox_02.jpg             matched             PASS
```
```text
tests/test_mismatch_guard.py::test_guard_accepts_vulpes_vulpes_synonym_post PASSED [ 35%]
```

---

## Safety Layer

### [x] The mismatch guard rejects incorrect recommendations — the wolf-on-a-fox-post scenario provably fails
- Output from `python scripts/run_probes.py` (Probe 3):
```text
[PROBE 3] Forced wolf (gray_wolf_01.jpg) on fox post -> guard_passed=False
  Rejection reason: Animal category mismatch: expected red fox, detected gray wolf; Semantic similarity below threshold (0.506 < 0.620)
```

### [x] Rejections include a human-readable explanation
- Verified in `tests/test_mismatch_guard.py` and Probe 3/4 outputs above (`"Animal category mismatch: expected red fox, detected gray wolf..."`).

### [x] When no image clears the bar, the system answers "no confident match" with reasons
- Output from `python scripts/run_probes.py` (Probe 4):
```text
[PROBE 4] Out-of-domain post -> status=no_confident_match
  Explanation: No confident match: 0 of 48 candidates cleared the mismatch guard. Top candidate refused because: Low vision confidence (0.38 < 0.65); flagged for review; Category mismatch: expected technology, detected other; Subject mismatch: expected computing hardware, detected unclear animal silhouette; Semantic similarity below threshold (0.033 < 0.620)
```

---

## Backend

### [x] Database models for images, tags, embeddings, posts, suggestions, approvals/rejections — with the required indexes
- Alembic migration output (`alembic upgrade head`):
```text
INFO  [alembic.runtime.migration] Running upgrade  -> 0001_initial_schema, Initial schema for image understanding and matching engine.
```
- Models in `app/db/models.py`: `Image`, `ImageTag`, `ImageEmbedding`, `Post`, `PostEmbedding`, `BatchJob`, `Suggestion`, `ReviewDecision`, `CostLog` with tenant-scoped indexes (`ix_images_tenant_status`, `ix_image_tags_tenant_category`, `ix_image_tags_tenant_subject`, `ix_suggestions_tenant_post`, `ix_review_decisions_tenant_decision`, `ix_cost_logs_tenant_created`).

### [x] API endpoints validated; the review workflow (approve / reject / inspect why) exists
- Verified in `tests/test_api_endpoints.py::test_end_to_end_api_matching_guard_review_and_tenant_isolation`:
```text
tests/test_api_endpoints.py::test_end_to_end_api_matching_guard_review_and_tenant_isolation PASSED [  7%]
```
Covers `/images/ingest`, `/jobs/vision-batch`, `/posts`, `/posts/{id}/images`, `/posts/{id}/match-check`, `/reviews/{id}/approve`, tenant isolation (`X-Tenant-ID`), and clean `400`/`422` validation errors.

---

## Quality & Documentation

### [x] A small labeled evaluation dataset measures top-1 precision — the number is in your README
- Output from `python eval/run_eval.py` (Probe 5):
```text
Positive Eval Posts:      12
Top-1 Image Precision:    12/12 (100.0%)
Top-1 Subject Precision:  12/12 (100.0%)
Negative Refusal Rate:    2/2 (100.0%)
```

### [x] README with architecture explanation and diagram; the required files from Section 11 present
- Present in repo root: `README.md`, `capstone.yaml`, `EVIDENCE.md`, `BUILDLOG.md`, `.env.example`, `LICENSE`, `docs/DESIGN.md`.
- Full test suite summary (`pytest -v`):
```text
======================== 14 passed, 1 warning in 2.54s ========================
```
