from __future__ import annotations

from app.guard.mismatch_guard import MismatchGuard, infer_post_intent


def test_guard_accepts_confident_aligned_fox_match() -> None:
    guard = MismatchGuard(min_confidence=0.65, min_similarity=0.62)
    decision = guard.evaluate(
        post_title="The behavior of red foxes",
        post_body="Studying Vulpes vulpes in woodland clearings.",
        detected_subject="red fox",
        detected_category="animal",
        vision_confidence=0.94,
        similarity_score=0.89,
    )
    assert decision.passed is True
    assert "Confident match" in decision.reason


def test_guard_accepts_vulpes_vulpes_synonym_post() -> None:
    subj, cat = infer_post_intent(
        title="Ecological study of Vulpes vulpes",
        body="Observing wild fox species during autumn.",
    )
    assert subj == "red fox"
    assert cat == "animal"


def test_guard_rejects_wolf_on_red_fox_post() -> None:
    guard = MismatchGuard(min_confidence=0.65, min_similarity=0.62)
    decision = guard.evaluate(
        post_title="The behavior of red foxes",
        post_body="Unlike wolves, red foxes are mostly solitary hunters.",
        detected_subject="gray wolf",
        detected_category="animal",
        vision_confidence=0.92,
        similarity_score=0.74,
    )
    assert decision.passed is False
    assert "subject_mismatch" in decision.failed_checks
    assert "Animal category mismatch: expected red fox, detected gray wolf" in decision.reason


def test_guard_rejects_low_confidence_image() -> None:
    guard = MismatchGuard(min_confidence=0.65, min_similarity=0.62)
    decision = guard.evaluate(
        post_title="The behavior of red foxes",
        post_body="Red fox ecology",
        detected_subject="red fox",
        detected_category="animal",
        vision_confidence=0.41,
        similarity_score=0.88,
        image_status="flagged_low_confidence",
    )
    assert decision.passed is False
    assert "low_confidence" in decision.failed_checks


def test_guard_rejects_below_similarity_threshold() -> None:
    guard = MismatchGuard(min_confidence=0.65, min_similarity=0.62)
    decision = guard.evaluate(
        post_title="Quantum computing hardware",
        post_body="Superconducting qubits in cryogenic servers.",
        detected_subject="forest landscape",
        detected_category="landscape",
        vision_confidence=0.95,
        similarity_score=0.18,
    )
    assert decision.passed is False
    assert "low_similarity" in decision.failed_checks
    assert "category_mismatch" in decision.failed_checks
