from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

from app.ai.base import EmbeddingResult, VisionResult
from app.schemas.vision import ImageCategory, VisionMetadata

# Semantic concept axes (32 dimensions) so equivalent phrases ("red fox" & "Vulpes vulpes")
# land close together while sibling species ("gray wolf") remain distinguishable.
CONCEPT_LEXICON: Dict[str, List[Tuple[int, float]]] = {
    "red fox": [(0, 1.0), (1, 0.55), (2, 0.45), (3, 0.25)],
    "vulpes vulpes": [(0, 1.0), (1, 0.55), (2, 0.45), (3, 0.25)],
    "fox": [(0, 0.95), (1, 0.55), (2, 0.40), (3, 0.25)],
    "orange fur": [(0, 0.60), (4, 0.40)],
    "bushy tail": [(0, 0.50), (4, 0.30)],
    "gray wolf": [(5, 1.0), (1, 0.55), (2, 0.45), (3, 0.20)],
    "canis lupus": [(5, 1.0), (1, 0.55), (2, 0.45), (3, 0.20)],
    "wolf": [(5, 0.98), (1, 0.55), (2, 0.40), (3, 0.20)],
    "pack predator": [(5, 0.60), (2, 0.45)],
    "domestic dog": [(6, 1.0), (1, 0.35), (7, 0.50)],
    "canis familiaris": [(6, 1.0), (1, 0.35), (7, 0.50)],
    "dog": [(6, 0.95), (1, 0.30), (7, 0.45)],
    "puppy": [(6, 0.85), (7, 0.50)],
    "brown bear": [(8, 1.0), (2, 0.45), (3, 0.35)],
    "ursus arctos": [(8, 1.0), (2, 0.45), (3, 0.35)],
    "bear": [(8, 0.95), (2, 0.40), (3, 0.35)],
    "grizzly": [(8, 0.90), (2, 0.40), (3, 0.30)],
    "white-tailed deer": [(9, 1.0), (2, 0.35), (3, 0.45)],
    "deer": [(9, 0.95), (2, 0.35), (3, 0.45)],
    "antlers": [(9, 0.70), (3, 0.30)],
    "forest landscape": [(10, 1.0), (3, 0.65), (11, 0.40)],
    "woodland": [(10, 0.75), (3, 0.70)],
    "forest": [(3, 0.65), (10, 0.50)],
    "pine trees": [(10, 0.70), (3, 0.55)],
    "mountain": [(10, 0.75), (11, 0.65)],
    "canid": [(1, 0.85), (2, 0.30)],
    "wildlife": [(2, 0.75), (3, 0.40)],
    "animal": [(2, 0.45)],
    "quantum": [(16, 1.0), (17, 0.70)],
    "computing": [(16, 0.85), (17, 0.85)],
    "server": [(17, 0.95), (18, 0.50)],
    "microchip": [(17, 0.95), (16, 0.60)],
    "sourdough": [(20, 1.0), (21, 0.65)],
    "bread": [(20, 0.95), (21, 0.60)],
    "cuisine": [(21, 0.90)],
    "blurry": [(24, 0.80)],
    "unclear": [(24, 0.80)],
    "abstract": [(24, 0.80)],
    "autumn": [(12, 0.65), (3, 0.25)],
    "winter": [(13, 0.65)],
    "snow": [(13, 0.65)],
    "riverbank": [(14, 0.65)],
    "meadow": [(15, 0.65)],
    "sunrise": [(11, 0.55)],
    "den": [(19, 0.65)],
    "night": [(22, 0.65)],
    "mossy": [(23, 0.65)],
}

VISION_PROFILES: Dict[str, VisionMetadata] = {
    "red_fox": VisionMetadata(
        subject="red fox",
        category=ImageCategory.ANIMAL,
        attributes=["orange fur", "wild", "forest", "bushy tail"],
        caption="A red fox standing alertly in a sunlit woodland clearing",
        confidence=0.94,
    ),
    "gray_wolf": VisionMetadata(
        subject="gray wolf",
        category=ImageCategory.ANIMAL,
        attributes=["gray fur", "wild", "forest", "pack predator"],
        caption="A gray wolf walking through a misty pine forest",
        confidence=0.92,
    ),
    "dog": VisionMetadata(
        subject="domestic dog",
        category=ImageCategory.ANIMAL,
        attributes=["pet", "collar", "friendly", "grass"],
        caption="A domestic dog sitting outdoors on green grass",
        confidence=0.93,
    ),
    "bear": VisionMetadata(
        subject="brown bear",
        category=ImageCategory.ANIMAL,
        attributes=["brown fur", "wild", "large mammal", "forest"],
        caption="A large brown bear foraging near a woodland stream",
        confidence=0.91,
    ),
    "deer": VisionMetadata(
        subject="white-tailed deer",
        category=ImageCategory.ANIMAL,
        attributes=["antlers", "wild", "meadow", "brown coat"],
        caption="A white-tailed deer standing in a quiet forest meadow",
        confidence=0.90,
    ),
    "landscape": VisionMetadata(
        subject="forest landscape",
        category=ImageCategory.LANDSCAPE,
        attributes=["pine trees", "mist", "mountain", "sunrise"],
        caption="A misty pine forest landscape stretching toward distant mountains",
        confidence=0.95,
    ),
    "low_confidence": VisionMetadata(
        subject="unclear animal silhouette",
        category=ImageCategory.OTHER,
        attributes=["blurry", "low light", "motion blur"],
        caption="A dark blurry silhouette in heavy motion blur with unclear subject",
        confidence=0.41,
    ),
}


class DeterministicAIProvider:
    """Offline deterministic AI provider for local runs and automated tests.

    Emulates Gemini Flash structured output and semantic embeddings while recording
    realistic token counts and cost attribution without requiring external network access.
    """

    def __init__(self, vision_model: str = "deterministic-vision-v1", embed_model: str = "deterministic-embed-v1") -> None:
        self._vision_model = vision_model
        self._embed_model = embed_model

    def analyze_image(
        self,
        image_path: str,
        filename: str,
        source_hint: Optional[str] = None,
    ) -> VisionResult:
        hint = f"{filename} {source_hint or ''} {image_path}".lower()
        profile = self._match_profile(hint)

        # Slight deterministic variation in confidence by filename hash while keeping ranges intact.
        digest = int(hashlib.sha256(filename.encode("utf-8")).hexdigest()[:4], 16)
        jitter = ((digest % 7) - 3) * 0.01
        conf = max(0.15, min(0.99, round(profile.confidence + jitter, 2)))

        attrs = list(profile.attributes)
        caption = profile.caption
        context_tags = ("autumn", "winter", "snow", "riverbank", "meadow", "sunrise", "den", "night", "mossy")
        matched_ctx = [kw for kw in context_tags if kw in hint]
        if matched_ctx:
            for kw in matched_ctx:
                if kw not in attrs and len(attrs) < 10:
                    attrs.append(kw)
            caption = f"{profile.caption} near {' and '.join(matched_ctx)}"

        metadata = VisionMetadata(
            subject=profile.subject,
            category=profile.category,
            attributes=attrs,
            caption=caption,
            confidence=conf,
        )
        return VisionResult(
            metadata=metadata,
            input_tokens=258,
            output_tokens=62,
            estimated_cost_usd=0.000076,
            model_name=self._vision_model,
            provider_mode="deterministic",
        )

    def embed_text(self, text: str, task_type: str = "SEMANTIC_SIMILARITY") -> EmbeddingResult:
        dim = 32
        vec = [0.0] * dim
        lowered = text.lower()

        matched_any = False
        for phrase, weights in CONCEPT_LEXICON.items():
            if phrase in lowered:
                matched_any = True
                for axis, weight in weights:
                    vec[axis] += weight

        # Add weak deterministic hash tail so distinct texts don't produce zero vectors.
        tokens = [t.strip(".,!?;:\"'()[]") for t in lowered.split() if len(t.strip(".,!?;:\"'()[]")) > 2]
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            axis = 25 + (h % 7)
            vec[axis] += 0.08 if matched_any else 0.35

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        normalized = [round(v / norm, 6) for v in vec]

        in_tokens = max(4, len(tokens) * 2)
        cost = round((in_tokens / 1_000_000) * 0.15, 8)
        return EmbeddingResult(
            vector=normalized,
            input_tokens=in_tokens,
            estimated_cost_usd=cost,
            model_name=self._embed_model,
            provider_mode="deterministic",
        )

    @staticmethod
    def _match_profile(hint: str) -> VisionMetadata:
        if "low_conf" in hint or "blurry" in hint or "obscured" in hint or "ambiguous" in hint:
            return VISION_PROFILES["low_confidence"]
        if "fox" in hint or "vulpes" in hint:
            return VISION_PROFILES["red_fox"]
        if "wolf" in hint or "lupus" in hint:
            return VISION_PROFILES["gray_wolf"]
        if "dog" in hint or "puppy" in hint or "canine_pet" in hint:
            return VISION_PROFILES["dog"]
        if "bear" in hint or "grizzly" in hint or "ursus" in hint:
            return VISION_PROFILES["bear"]
        if "deer" in hint or "stag" in hint or "fawn" in hint:
            return VISION_PROFILES["deer"]
        if "forest" in hint or "landscape" in hint or "mountain" in hint or "woodland" in hint:
            return VISION_PROFILES["landscape"]
        return VISION_PROFILES["low_confidence"]
