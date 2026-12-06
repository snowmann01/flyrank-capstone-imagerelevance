"""Evaluate Top-1 precision and Mismatch Guard refusal accuracy on eval_dataset.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import build_ai_provider
from app.config import get_settings
from app.db.session import SessionLocal
from app.schemas.api import PostCreateRequest
from app.services.matching import MatchingService

EVAL_PATH = ROOT / "eval" / "eval_dataset.json"


def run_evaluation(tenant_id: str = "default") -> dict:
    settings = get_settings()
    ai_provider = build_ai_provider(settings)
    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    db = SessionLocal()
    try:
        matcher = MatchingService(db=db, settings=settings, ai_provider=ai_provider)
        pos_total = 0
        pos_top1_correct = 0
        pos_subject_correct = 0
        neg_total = 0
        neg_refused_correctly = 0

        print(f"{'ID':<9} {'Expected':<26} {'Predicted':<26} {'Status':<19} {'Outcome'}")
        print("-" * 98)

        for item in dataset:
            post = matcher.upsert_post(
                tenant_id=tenant_id,
                payload=PostCreateRequest(
                    external_id=item["external_id"],
                    title=item["title"],
                    body=item["body"],
                ),
            )
            res = matcher.match_images_for_post(tenant_id=tenant_id, post_id=post.id, top_k=5)
            expected_file = item["expected_filename"]
            expected_subj = item["expected_subject"]

            if expected_file is None:
                neg_total += 1
                ok = res.status == "no_confident_match"
                if ok:
                    neg_refused_correctly += 1
                pred_label = res.best_match.filename if res.best_match else "<refused>"
                print(
                    f"{item['external_id']:<9} {'<no match>':<26} {pred_label:<26} "
                    f"{res.status:<19} {'PASS' if ok else 'FAIL'}"
                )
            else:
                pos_total += 1
                pred_file = res.best_match.filename if res.best_match else "<none>"
                pred_subj = res.best_match.subject if res.best_match else "<none>"
                top1_ok = pred_file == expected_file
                subj_ok = pred_subj == expected_subj
                if top1_ok:
                    pos_top1_correct += 1
                if subj_ok:
                    pos_subject_correct += 1
                print(
                    f"{item['external_id']:<9} {expected_file:<26} {pred_file:<26} "
                    f"{res.status:<19} {'PASS' if top1_ok else 'FAIL'}"
                )

        top1_precision = (pos_top1_correct / pos_total) if pos_total else 0.0
        subj_precision = (pos_subject_correct / pos_total) if pos_total else 0.0
        guard_refusal_acc = (neg_refused_correctly / neg_total) if neg_total else 0.0

        print("-" * 98)
        print(f"Positive Eval Posts:      {pos_total}")
        print(f"Top-1 Image Precision:    {pos_top1_correct}/{pos_total} ({top1_precision:.1%})")
        print(f"Top-1 Subject Precision:  {pos_subject_correct}/{pos_total} ({subj_precision:.1%})")
        print(f"Negative Refusal Rate:    {neg_refused_correctly}/{neg_total} ({guard_refusal_acc:.1%})")

        return {
            "positive_total": pos_total,
            "top1_correct": pos_top1_correct,
            "top1_precision": round(top1_precision, 4),
            "subject_precision": round(subj_precision, 4),
            "negative_total": neg_total,
            "negative_refused": neg_refused_correctly,
            "negative_refusal_accuracy": round(guard_refusal_acc, 4),
        }
    finally:
        db.close()


if __name__ == "__main__":
    run_evaluation()
