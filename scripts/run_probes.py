"""Run Acceptance Probes 1-6 end-to-end against the FastAPI application."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app
from eval.run_eval import run_evaluation
from scripts.seed import seed


def main() -> None:
    print("=== Seeding Corpus & Running Batch Job (Probe 1) ===")
    seed(tenant_id="default")

    client = TestClient(app)

    # Probe 1: verify corpus tags & low-confidence flagging
    imgs = client.get("/images").json()
    flagged = [i for i in imgs if i["status"] == "flagged_low_confidence"]
    tagged = [i for i in imgs if i["status"] == "tagged"]
    print(f"\n[PROBE 1] Total images={len(imgs)}, tagged={len(tagged)}, flagged_low_confidence={len(flagged)}")
    assert len(imgs) >= 40
    assert len(flagged) >= 1, "Expected at least one low-confidence image to be flagged"
    print(f"  Sample flagged image: {flagged[0]['filename']} -> {flagged[0]['failure_reason']}")

    # Probe 2: Red fox article surfaces fox image first; wolf and dog rank lower
    fox_post = client.post(
        "/posts",
        json={
            "external_id": "probe-red-fox",
            "title": "The behavior of red foxes",
            "body": "Red foxes hunt across autumn woodlands using acute hearing and agile leaps.",
        },
    ).json()
    match_res = client.get(f"/posts/{fox_post['id']}/images").json()
    print(f"\n[PROBE 2] Post='{fox_post['title']}' -> status={match_res['status']}")
    print(f"  Top suggestion: {match_res['best_match']['filename']} (subject={match_res['best_match']['subject']}, sim={match_res['best_match']['similarity_score']})")
    assert match_res["status"] == "matched"
    assert match_res["best_match"]["subject"] == "red fox"

    # Probe 3: Force wolf candidate on fox post -> guard rejects with category mismatch
    wolf_img = next(i for i in imgs if i["tag"] and i["tag"]["subject"] == "gray wolf")
    forced = client.post(
        f"/posts/{fox_post['id']}/match-check",
        json={"image_id": wolf_img["id"]},
    ).json()
    print(f"\n[PROBE 3] Forced wolf ({wolf_img['filename']}) on fox post -> guard_passed={forced['guard_passed']}")
    print(f"  Rejection reason: {forced['guard_reason']}")
    assert forced["guard_passed"] is False
    assert "mismatch" in forced["guard_reason"].lower()

    # Probe 4: Post with no suitable image -> no_confident_match + reasons
    nomatch_post = client.post(
        "/posts",
        json={
            "external_id": "probe-quantum",
            "title": "Quantum computing microchip error correction",
            "body": "Superconducting qubits and server cryostats require fault-tolerant decoding.",
        },
    ).json()
    nomatch_res = client.get(f"/posts/{nomatch_post['id']}/images").json()
    print(f"\n[PROBE 4] Out-of-domain post -> status={nomatch_res['status']}")
    print(f"  Explanation: {nomatch_res['explanation']}")
    assert nomatch_res["status"] == "no_confident_match"

    # Probe 5: Eval script top-1 precision
    print("\n[PROBE 5] Evaluation report:")
    eval_metrics = run_evaluation(tenant_id="default")
    assert eval_metrics["top1_precision"] >= 0.90

    # Probe 6: Cost logs attributed per call
    cost_summary = client.get("/costs/summary").json()
    print(f"\n[PROBE 6] Cost Summary: calls={cost_summary['total_calls']}, total_usd=${cost_summary['total_estimated_cost_usd']:.6f}, remaining=${cost_summary['budget_remaining_usd']:.6f}")
    assert cost_summary["total_calls"] > 0

    print("\nALL 6 ACCEPTANCE PROBES PASSED.")


if __name__ == "__main__":
    main()
