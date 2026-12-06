from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.vision import ImageCategory, VisionMetadata


def test_valid_vision_metadata_normalizes_fields() -> None:
    meta = VisionMetadata.model_validate_json(
        '{"subject": "  Red Fox ", "category": "animal", '
        '"attributes": ["Orange Fur", "Forest", "orange fur"], '
        '"caption": "A red fox standing in an autumn forest", "confidence": 0.94}'
    )
    assert meta.subject == "red fox"
    assert meta.category == ImageCategory.ANIMAL
    assert meta.attributes == ["orange fur", "forest"]
    assert meta.confidence == 0.94


@pytest.mark.parametrize(
    "payload",
    [
        '{"subject": "fox", "category": "invalid_cat", "attributes": ["fur"], "caption": "Valid length caption here", "confidence": 0.9}',
        '{"subject": "fox", "category": "animal", "attributes": [], "caption": "Valid length caption here", "confidence": 0.9}',
        '{"subject": "fox", "category": "animal", "attributes": ["fur"], "caption": "Valid length caption here", "confidence": 1.4}',
        '{"subject": "fox", "category": "animal", "attributes": ["fur"], "caption": "short", "confidence": 0.9}',
        'not valid json at all',
    ],
)
def test_invalid_vision_output_rejected_by_schema(payload: str) -> None:
    with pytest.raises(ValidationError):
        VisionMetadata.model_validate_json(payload)
