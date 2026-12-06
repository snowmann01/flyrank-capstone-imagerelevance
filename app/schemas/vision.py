from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field, field_validator


class ImageCategory(str, Enum):
    """Supported high-level image categories."""

    ANIMAL = "animal"
    LANDSCAPE = "landscape"
    TECHNOLOGY = "technology"
    FOOD = "food"
    ARCHITECTURE = "architecture"
    OTHER = "other"


class VisionMetadata(BaseModel):
    """Strict schema for structured vision model output.

    Every vision response is validated with `VisionMetadata.model_validate_json`
    or `model_validate` before acceptance; malformed or out-of-range outputs
    raise a ValidationError and are retried or flagged.
    """

    subject: str = Field(..., min_length=2, max_length=100, description="Primary subject in the image")
    category: ImageCategory = Field(..., description="Top-level image category")
    attributes: List[str] = Field(..., min_length=1, max_length=10, description="Visual attributes and context tags")
    caption: str = Field(..., min_length=10, max_length=500, description="Concise factual image description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence in [0.0, 1.0]")

    @field_validator("subject", "caption")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank")
        return cleaned

    @field_validator("subject")
    @classmethod
    def normalize_subject(cls, value: str) -> str:
        return " ".join(value.strip().lower().split())

    @field_validator("attributes")
    @classmethod
    def normalize_attributes(cls, values: List[str]) -> List[str]:
        cleaned: List[str] = []
        for item in values:
            norm = " ".join(item.strip().lower().split())
            if norm and norm not in cleaned:
                cleaned.append(norm)
        if not cleaned:
            raise ValueError("At least one non-empty attribute is required")
        return cleaned
