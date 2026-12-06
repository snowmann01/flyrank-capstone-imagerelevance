from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from app.schemas.guard import GuardDecision

# Canonical subject aliases -> (canonical_subject, canonical_category)
SUBJECT_ALIASES: List[Tuple[Tuple[str, ...], str, str]] = [
    (
        ("red fox", "red foxes", "vulpes vulpes", "wild fox", "foxes", "fox"),
        "red fox",
        "animal",
    ),
    (
        ("gray wolf", "grey wolf", "gray wolves", "grey wolves", "canis lupus", "timber wolf", "wolves", "wolf"),
        "gray wolf",
        "animal",
    ),
    (
        ("domestic dog", "domestic dogs", "canis familiaris", "golden retriever", "labrador", "puppy", "puppies", "dogs", "dog"),
        "domestic dog",
        "animal",
    ),
    (
        ("brown bear", "brown bears", "grizzly bear", "grizzly", "ursus arctos", "bears", "bear"),
        "brown bear",
        "animal",
    ),
    (
        ("white-tailed deer", "white tailed deer", "deer", "stag", "fawn", "antlers"),
        "white-tailed deer",
        "animal",
    ),
    (
        ("forest landscape", "woodland landscape", "pine forest", "misty forest", "mountain forest", "woodland"),
        "forest landscape",
        "landscape",
    ),
    (
        ("quantum computing", "quantum processor", "server rack", "microchip"),
        "computing hardware",
        "technology",
    ),
    (
        ("sourdough bread", "sourdough", "artisan bread", "bakery loaf"),
        "sourdough bread",
        "food",
    ),
]

CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "animal": ("wildlife", "mammal", "predator", "species", "habitat", "canid", "animal"),
    "landscape": ("scenery", "wilderness", "forest", "mountain", "trail", "sunrise"),
    "technology": ("software", "hardware", "algorithm", "quantum", "server", "cpu", "data center"),
    "food": ("recipe", "baking", "culinary", "kitchen", "bread", "ingredient"),
}


def normalize_subject(raw_subject: Optional[str]) -> Optional[str]:
    """Map raw subject text or synonym to its canonical subject label."""
    if not raw_subject:
        return None
    cleaned = " ".join(raw_subject.strip().lower().split())
    if not cleaned:
        return None
    for aliases, canonical, _ in SUBJECT_ALIASES:
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", cleaned):
                return canonical
    return cleaned


def infer_post_intent(
    title: str,
    body: str,
    explicit_subject: Optional[str] = None,
    explicit_category: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Infer the primary expected subject and category from a blog post.

    Checks explicit metadata first, then title (high signal), then body text.
    """
    norm_explicit_subj = normalize_subject(explicit_subject)
    norm_explicit_cat = explicit_category.strip().lower() if explicit_category else None

    detected_subj = norm_explicit_subj
    detected_cat = norm_explicit_cat

    # Title takes precedence over body so comparative mentions ("unlike wolves, red foxes...")
    # resolve to the title's primary subject.
    for text_block in (title.lower(), body.lower()):
        if detected_subj is not None:
            break
        for aliases, canonical, category in SUBJECT_ALIASES:
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", text_block):
                    detected_subj = canonical
                    if detected_cat is None:
                        detected_cat = category
                    break
            if detected_subj is not None:
                break

    if detected_cat is None and detected_subj is not None:
        for _, canonical, category in SUBJECT_ALIASES:
            if canonical == detected_subj:
                detected_cat = category
                break

    if detected_cat is None:
        combined = f"{title} {body}".lower()
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", combined) for kw in keywords):
                detected_cat = category
                break

    return detected_subj, detected_cat


class MismatchGuard:
    """Decision core that accepts confident, semantically aligned images and refuses wrong matches."""

    def __init__(self, min_confidence: float = 0.65, min_similarity: float = 0.62) -> None:
        self.min_confidence = min_confidence
        self.min_similarity = min_similarity

    def evaluate(
        self,
        *,
        post_title: str,
        post_body: str,
        detected_subject: str,
        detected_category: str,
        vision_confidence: float,
        similarity_score: float,
        image_status: str = "tagged",
        explicit_subject: Optional[str] = None,
        explicit_category: Optional[str] = None,
    ) -> GuardDecision:
        """Evaluate whether an image candidate is safe and accurate for a post."""
        expected_subject, expected_category = infer_post_intent(
            title=post_title,
            body=post_body,
            explicit_subject=explicit_subject,
            explicit_category=explicit_category,
        )

        norm_detected_subject = normalize_subject(detected_subject) or detected_subject.strip().lower()
        norm_detected_category = detected_category.strip().lower()

        failed_checks: List[str] = []
        reasons: List[str] = []

        # 1. Vision confidence & image status gate
        if image_status == "flagged_low_confidence" or vision_confidence < self.min_confidence:
            failed_checks.append("low_confidence")
            reasons.append(
                f"Low vision confidence ({vision_confidence:.2f} < {self.min_confidence:.2f}); flagged for review"
            )

        # 2. Category compatibility gate
        if expected_category and norm_detected_category != expected_category:
            failed_checks.append("category_mismatch")
            reasons.append(
                f"Category mismatch: expected {expected_category}, detected {norm_detected_category}"
            )

        # 3. Subject alignment gate (prevents fox <-> wolf <-> dog cross-matching)
        if expected_subject and norm_detected_subject != expected_subject:
            failed_checks.append("subject_mismatch")
            if expected_category == "animal" or norm_detected_category == "animal":
                reasons.append(
                    f"Animal category mismatch: expected {expected_subject}, detected {norm_detected_subject}"
                )
            else:
                reasons.append(
                    f"Subject mismatch: expected {expected_subject}, detected {norm_detected_subject}"
                )

        # 4. Semantic similarity threshold gate
        if similarity_score < self.min_similarity:
            failed_checks.append("low_similarity")
            reasons.append(
                f"Semantic similarity below threshold ({similarity_score:.3f} < {self.min_similarity:.3f})"
            )

        passed = len(failed_checks) == 0
        reason = (
            f"Confident match: subject '{norm_detected_subject}' aligns with post "
            f"(similarity={similarity_score:.3f}, confidence={vision_confidence:.2f})"
            if passed
            else "; ".join(reasons)
        )

        return GuardDecision(
            passed=passed,
            reason=reason,
            failed_checks=failed_checks,
            similarity_score=round(similarity_score, 4),
            vision_confidence=round(vision_confidence, 4),
            expected_subject=expected_subject,
            expected_category=expected_category,
            detected_subject=norm_detected_subject,
            detected_category=norm_detected_category,
            thresholds={
                "min_confidence": self.min_confidence,
                "min_similarity": self.min_similarity,
            },
        )
